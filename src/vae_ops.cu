#include "vae_ops.hpp"

#include "ops.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cuda_runtime.h>
#include <stdexcept>

namespace pi3d {
namespace {
constexpr int threads = 256;
constexpr std::size_t mib = 1u << 20;

__global__ void expand_bf16(int count, const std::uint16_t* src, float* dst) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i < count) dst[i] = __uint_as_float(std::uint32_t(src[i]) << 16);
}

__global__ void silu_kernel(std::size_t count, float* x) {
    const std::size_t i = std::size_t(blockIdx.x) * threads + threadIdx.x;
    if (i < count) x[i] /= 1.f + expf(-x[i]);
}

// Each block builds one flattened convolution patch, in the checkpoint's filter order.
__global__ void dense_patches(const float* x, int first, int side, int in, float* patches) {
    __shared__ int neighbors[27];
    const int k = threadIdx.x;
    if (k < 27) {
        const int row = first + blockIdx.x;
        const int a = row / (side * side) + k / 9 - 1;
        const int b = row / side % side + k / 3 % 3 - 1;
        const int c = row % side + k % 3 - 1;
        neighbors[k] =
            a >= 0 && a < side && b >= 0 && b < side && c >= 0 && c < side ? (a * side + b) * side + c : -1;
    }
    __syncthreads();
    patches += blockIdx.x * (27 * in);
    for (int j = threadIdx.x; j < 27 * in; j += threads) {
        const int src = neighbors[j % 27];
        patches[j] = src < 0 ? 0.f : x[std::size_t(src) * in + j / 27];
    }
}

__global__ void sparse_patches(const float* x, const int* map, int in, float* patches) {
    // A warp reads contiguous channels from one neighbor at a time.
    for (int k = threadIdx.x / 32; k < 27; k += threads / 32) {
        const int p = blockIdx.x * 27 + k;
        const int src = map[p];
        for (int c = threadIdx.x % 32; c < in; c += 32)
            patches[p * in + c] = src < 0 ? 0.f : x[std::size_t(src) * in + c];
    }
}
} // namespace

VaeOps::VaeOps(const Weights& weights, std::size_t budget) : weights(weights) {
    std::size_t free, total;
    check(cudaMemGetInfo(&free, &total));
    remaining = free - std::min(free, 256 * mib);
    if (budget) remaining = std::min(remaining, budget);
    check(cublasCreate(&handle));
}

VaeOps::~VaeOps() {
    cublasDestroy(handle);
}

void* VaeOps::reserve(std::size_t bytes) {
    if (!bytes) return nullptr;
    if (bytes > remaining)
        throw std::runtime_error("VAE device budget exceeded: need " + std::to_string(bytes) + " bytes, " +
                                 std::to_string(remaining) + " available");
    void* p = nullptr;
    check(cudaMalloc(&p, bytes));
    remaining -= bytes;
    return p;
}

void VaeOps::Release::operator()(void* p) const {
    cudaFree(p);
    owner->remaining += bytes;
}

VaeOps::Features VaeOps::parameter(const std::string& name, const std::vector<std::size_t>& shape) {
    const auto& t = weights.at(name);
    if (t.dtype != "BF16" || t.shape != shape)
        throw std::runtime_error("unexpected dtype or shape for " + name);
    const auto count = t.bytes / sizeof(std::uint16_t);
    auto result = allocate<float>(count);
    // Stream up to 8 MiB at a time; the largest filter is over 200 MiB even before expansion.
    const auto capacity =
        std::min(count, std::clamp(remaining / sizeof(std::uint16_t), std::size_t{1}, 4 * mib));
    auto packed = allocate<std::uint16_t>(capacity);
    auto host = std::make_unique_for_overwrite<std::uint16_t[]>(capacity);
    Tensor chunk = t;
    for (std::size_t first = 0; first < count; first += capacity) {
        const int n = static_cast<int>(std::min(count - first, capacity));
        chunk.bytes = n * sizeof(std::uint16_t);
        weights.read(chunk, host.get(), chunk.bytes);
        check(cudaMemcpy(packed.get(), host.get(), chunk.bytes, cudaMemcpyHostToDevice));
        expand_bf16<<<(n + threads - 1) / threads, threads>>>(n, packed.get(), result.get() + first);
        check(cudaGetLastError());
        chunk.offset += chunk.bytes;
    }
    return result;
}

VaeOps::Features VaeOps::conv(const std::string& name, const float* x, int rows, int in, int out, int side,
                              const int* map) {
    if (rows <= 0 || in <= 0 || in > INT_MAX / 27 || out <= 0 ||
        (!map && (side <= 0 || std::size_t(side) * side * side != std::size_t(rows))))
        throw std::runtime_error("invalid convolution dimensions for " + name);
    const std::size_t ci = in, co = out;
    auto y = allocate<float>(rows * co);
    auto bias = parameter(name + ".bias", {co});
    auto w =
        map ? parameter(name + ".weight", {co, 3, 3, 3, ci}) : parameter(name + ".weight", {co, ci, 3, 3, 3});
    const int width = 27 * in;
    const auto capacity = std::min(remaining, 96 * mib) / (width * sizeof(float));
    if (!capacity) throw std::runtime_error("VAE device budget cannot fit one convolution patch for " + name);
    const int tile = static_cast<int>(std::min<std::size_t>(capacity, rows));
    auto patches = allocate<float>(tile * width);
    for (int first = 0; first < rows;) {
        const int n = std::min(tile, rows - first);
        if (map)
            sparse_patches<<<n, threads>>>(x, map + std::size_t(first) * 27, in, patches.get());
        else
            dense_patches<<<n, threads>>>(x, first, side, in, patches.get());
        check(cudaGetLastError());
        dense(handle, n, width, out, patches.get(), w.get(), bias.get(), y.get() + first * co);
        first += n;
    }
    return y;
}

VaeOps::Features VaeOps::linear(const std::string& name, const float* x, int rows, int in, int out,
                                bool silu) {
    if (rows <= 0 || in <= 0 || out <= 0 || rows > (INT_MAX - threads + 1) / out)
        throw std::runtime_error("invalid linear dimensions for " + name);
    const std::size_t ci = in, co = out;
    auto y = allocate<float>(rows * co);
    auto bias = parameter(name + ".bias", {co});
    auto w = parameter(name + ".weight", {co, ci});
    dense(handle, rows, in, out, x, w.get(), bias.get(), y.get(), silu);
    return y;
}

void VaeOps::norm(const std::string& name, float* x, int rows, int width, float eps, bool silu) {
    if (rows <= 0 || width <= 0) throw std::runtime_error("invalid VAE normalization dimensions");
    const std::size_t channels = width;
    if (name.empty()) {
        normalize(rows, width, x, x, eps);
    } else {
        auto scale = parameter(name + ".weight", {channels});
        auto shift = parameter(name + ".bias", {channels});
        normalize(rows, width, x, x, eps, shift.get(), scale.get());
    }
    if (silu) {
        const auto count = rows * channels;
        silu_kernel<<<(count + threads - 1) / threads, threads>>>(count, x);
        check(cudaGetLastError());
    }
}
} // namespace pi3d
