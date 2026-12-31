#include "runtime/runtime.hpp"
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

__device__ int child_neighbor(const int* parents, VaeOps::Refinement children, int row, int tap) {
    const int slot = children.slots[row];
    // Adding two to (child bit + signed displacement) makes the quotient the parent
    // tap in [0,2] and leaves the neighboring child's low bit unchanged.
    const int x = (slot & 1) + tap / 9 + 1;
    const int y = ((slot >> 1) & 1) + tap / 3 % 3 + 1;
    const int z = ((slot >> 2) & 1) + tap % 3 + 1;
    const int parent = parents[slot / 8 * 27 + x / 2 * 9 + y / 2 * 3 + z / 2];
    if (parent < 0) return -1;
    const int child = parent * 8 + (x & 1) + 2 * (y & 1) + 4 * (z & 1);
    const int neighbor = children.offsets[child];
    return neighbor == children.offsets[child + 1] ? -1 : neighbor;
}

__global__ void refine_kernel(int count, const int* parents, VaeOps::Refinement children, int* map) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i < count) map[i] = child_neighbor(parents, children, i / 27, i % 27);
}

template <bool refine, class T>
__global__ void sparse_patches(const T* x, const int* map, int first, int in, T* patches,
                               VaeOps::Refinement children) {
    const int row = first + blockIdx.x;
    __shared__ int neighbors[27];
    if constexpr (refine) {
        if (threadIdx.x < 27) neighbors[threadIdx.x] = child_neighbor(map, children, row, threadIdx.x);
        __syncthreads();
    }
    // A warp reads contiguous channels from one neighbor at a time.
    for (int k = threadIdx.x / 32; k < 27; k += threads / 32) {
        const int p = blockIdx.x * 27 + k;
        const int src = refine ? neighbors[k] : map[std::size_t(row) * 27 + k];
        for (int c = threadIdx.x % 32; c < in; c += 32)
            patches[p * in + c] = src < 0 ? T{} : x[std::size_t(src) * in + c];
    }
}

__global__ void select_children(const float* packed, const int* offsets, int width, float* out) {
    // A block owns one parent; each warp copies one selected slot into its global scan position.
    const int slot = blockIdx.x * 8 + threadIdx.x / 32;
    const int row = offsets[slot];
    if (row == offsets[slot + 1]) return;
    for (int c = threadIdx.x % 32; c < width; c += 32)
        out[std::size_t(row) * width + c] = packed[slot * width + c];
}
} // namespace

VaeOps::VaeOps(const Weights& weights, std::size_t budget) : weights(weights) {
    std::size_t free, total;
    check(cudaMemGetInfo(&free, &total));
    remaining = free - std::min(free, 256 * mib);
    if (budget) remaining = std::min(remaining, budget);
    limit = remaining;
    check(cublasCreate(&handle));
}

VaeOps::~VaeOps() {
    cublasDestroy(handle);
}

void VaeOps::budget_exceeded(std::size_t bytes) const {
    throw BudgetExceeded("VAE device budget exceeded: need " + std::to_string(bytes) + " bytes, " +
                         std::to_string(remaining) + " available of " + std::to_string(limit));
}

void* VaeOps::reserve(std::size_t bytes) {
    if (!bytes) return nullptr;
    if (bytes > remaining) budget_exceeded(bytes);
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
    // Reuse host pages across layers. The synchronous upload consumes each chunk before the next read.
    if (capacity > staging_capacity) {
        staging = std::make_unique_for_overwrite<std::uint16_t[]>(capacity);
        staging_capacity = capacity;
    }
    Tensor chunk = t;
    for (std::size_t first = 0; first < count; first += capacity) {
        const int n = static_cast<int>(std::min(count - first, capacity));
        chunk.bytes = n * sizeof(std::uint16_t);
        weights.read(chunk, staging.get(), chunk.bytes);
        check(cudaMemcpy(packed.get(), staging.get(), chunk.bytes, cudaMemcpyHostToDevice));
        expand_bf16<<<(n + threads - 1) / threads, threads>>>(n, packed.get(), result.get() + first);
        check(cudaGetLastError());
        chunk.offset += chunk.bytes;
    }
    return result;
}

VaeOps::Buffer<int> VaeOps::refine_map(int rows, const int* parents, Refinement children) {
    const int count = rows * 27;
    auto map = allocate<int>(count);
    refine_kernel<<<(count + threads - 1) / threads, threads>>>(count, parents, children, map.get());
    check(cudaGetLastError());
    return map;
}

VaeOps::Features VaeOps::conv(const std::string& name, const float* x, int rows, int in, int out, int side,
                              const int* map, Selection selected, Refinement children) {
    if (rows <= 0 || in <= 0 || in > INT_MAX / 27 || out <= 0 ||
        (!map && (side <= 0 || std::size_t(side) * side * side != std::size_t(rows))) ||
        (selected.offsets && (!map || out % 8 || selected.rows <= 0 || selected.rows > 8LL * rows)))
        throw std::runtime_error("invalid convolution dimensions for " + name);
    const std::size_t ci = in, co = out;
    auto y = allocate<float>(selected.offsets ? selected.rows * (co / 8) : rows * co);
    auto bias = parameter(name + ".bias", {co});
    auto w =
        map ? parameter(name + ".weight", {co, 3, 3, 3, ci}) : parameter(name + ".weight", {co, ci, 3, 3, 3});
    const int width = 27 * in;
    // Keep the original patch tiling; the packed output is extra scratch, not part of the 96 MiB.
    const auto row_bytes = (width + (selected.offsets ? co : 0)) * sizeof(float);
    const auto patch_rows = std::max<std::size_t>(1, 96 * mib / (width * sizeof(float)));
    const auto capacity = std::min(remaining / row_bytes, patch_rows);
    if (!capacity) budget_exceeded(row_bytes);
    const int tile = static_cast<int>(std::min<std::size_t>(capacity, rows));
    auto patches = allocate<float>(tile * width);
    auto packed = allocate<float>(selected.offsets ? tile * co : 0);
    for (int first = 0; first < rows;) {
        checkpoint();
        const int n = std::min(tile, rows - first);
        if (children.slots)
            sparse_patches<true><<<n, threads>>>(x, map, first, in, patches.get(), children);
        else if (map && in % 4 == 0 && reinterpret_cast<std::uintptr_t>(x) % alignof(float4) == 0)
            sparse_patches<false><<<n, threads>>>(reinterpret_cast<const float4*>(x), map, first, in / 4,
                                                  reinterpret_cast<float4*>(patches.get()), children);
        else if (map)
            sparse_patches<false><<<n, threads>>>(x, map, first, in, patches.get(), children);
        else
            dense_patches<<<n, threads>>>(x, first, side, in, patches.get());
        check(cudaGetLastError());
        float* dst = packed ? packed.get() : y.get() + first * co;
        dense(handle, n, width, out, patches.get(), w.get(), bias.get(), dst);
        if (packed) {
            select_children<<<n, 8 * 32>>>(dst, selected.offsets + first * 8, out / 8, y.get());
            check(cudaGetLastError());
        }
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

void VaeOps::residual_mlp(const std::string& name, const float* x, float* residual, int rows, int width) {
    const int tile = std::min(rows, 16384);
    if (rows <= 0 || width <= 0 || width > (INT_MAX - threads + 1) / tile / 4)
        throw std::runtime_error("invalid MLP dimensions for " + name);
    const std::size_t channels = width, hidden = 4 * channels;
    auto up_bias = parameter(name + ".0.bias", {hidden});
    auto up = parameter(name + ".0.weight", {hidden, channels});
    auto down_bias = parameter(name + ".2.bias", {channels});
    auto down = parameter(name + ".2.weight", {channels, hidden});
    auto expanded = allocate<float>(tile * hidden);
    auto delta = allocate<float>(tile * channels);
    for (int first = 0; first < rows;) {
        const int n = std::min(tile, rows - first);
        // Anchor the last tile at the end so tiny tails don't select a different GEMM reduction.
        // Input is read-only; apply only the new rows of the overlapping projection.
        const int overlap = tile - n;
        dense(handle, tile, width, 4 * width, x + (first - overlap) * channels, up.get(), up_bias.get(),
              expanded.get(), true);
        dense(handle, tile, 4 * width, width, expanded.get(), down.get(), down_bias.get(), delta.get());
        add(n * width, residual + first * channels, delta.get() + overlap * channels);
        first += n;
    }
}

void VaeOps::norm(const std::string& name, float* x, int rows, int width, float eps, bool silu) {
    if (rows <= 0 || width <= 0) throw std::runtime_error("invalid VAE normalization dimensions");
    const std::size_t channels = width;
    if (name.empty()) {
        normalize(rows, width, x, x, eps, nullptr, nullptr, false, silu);
    } else {
        auto scale = parameter(name + ".weight", {channels});
        auto shift = parameter(name + ".bias", {channels});
        normalize(rows, width, x, x, eps, shift.get(), scale.get(), false, silu);
    }
}
} // namespace pi3d
