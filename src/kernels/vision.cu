#include "runtime/runtime.hpp"
#include "vision.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <limits>
#include <memory>
#include <stdexcept>

namespace pi3d::vision {
namespace {
constexpr int threads = 256;
constexpr int chunk = 8 * threads;
// The shared dense and normalization kernels index elements with signed ints.
constexpr int max_elements = INT_MAX - chunk;
constexpr int patch_capacity = (48 << 20) / sizeof(float);
thread_local std::size_t live_bytes = 0, budget_bytes = 0;

std::size_t available() {
    return budget_bytes ? budget_bytes - live_bytes : std::numeric_limits<std::size_t>::max();
}

template <class T> T* device(std::size_t count) {
    const auto bytes = count * sizeof(T);
    if (bytes > available())
        throw BudgetExceeded("Vision device budget exceeded: need " + std::to_string(bytes) + " bytes, " +
                             std::to_string(available()) + " available");
    T* ptr = nullptr;
    check(cudaMalloc(&ptr, bytes));
    live_bytes += bytes;
    return ptr;
}

template <class T> void release_device(T* ptr, std::size_t count) noexcept {
    if (ptr) {
        cudaFree(ptr);
        live_bytes -= count * sizeof(T);
    }
}

int grid(int n) {
    return (n + threads - 1) / threads;
}

template <class T> auto scratch(std::size_t count) {
    auto release = [count](T* p) { release_device(p, count); };
    return std::unique_ptr<T, decltype(release)>(device<T>(count), release);
}

__global__ void unpack(int n, const std::uint16_t* src, bool bf16, float* dst) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i < n)
        dst[i] = bf16 ? __uint_as_float(std::uint32_t(src[i]) << 16) : __half2float(__ushort_as_half(src[i]));
}

__global__ void activation(int n, float* x, Activation mode) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= n) return;
    const float a = x[i];
    switch (mode) {
    case Activation::relu:
        x[i] = fmaxf(a, 0.f);
        break;
    case Activation::silu:
        x[i] = a / (1.f + expf(-a));
        break;
    case Activation::gelu:
        x[i] = .5f * a * (1.f + erff(.7071067811865475f * a));
        break;
    case Activation::sigmoid:
        x[i] = 1.f / (1.f + expf(-a));
        break;
    }
}

__global__ void bilinear(int n, const float* x, int channels, int in, int out, float scale, float offset,
                         float* y) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= n) return;
    const int row = i / channels, c = i % channels;
    const float u = fmaxf(0.f, (row % out + offset) * scale - offset);
    const float v = fmaxf(0.f, (row / out + offset) * scale - offset);
    const int x0 = min(int(u), in - 1), x1 = min(x0 + 1, in - 1);
    const int y0 = min(int(v), in - 1), y1 = min(y0 + 1, in - 1);
    const float a = x[(y0 * in + x0) * channels + c], b = x[(y0 * in + x1) * channels + c];
    const float d = x[(y1 * in + x0) * channels + c], e = x[(y1 * in + x1) * channels + c];
    const float top = a + (u - x0) * (b - a), bottom = d + (u - x0) * (e - d);
    y[i] = top + (v - y0) * (bottom - top);
}

__global__ void copy_channels(int n, int width, int stride, const float* src, float* dst) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i < n) dst[i / width * stride + i % width] = src[i];
}

// Pack OIHW once so that im2col can read contiguous HWC spans for every tap.
__global__ void pack_filters(int n, int channels, int taps, const float* src, float* dst) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= n) return;
    const int tap = i / channels % taps, out = i / (channels * taps);
    dst[i] = src[(out * channels + i % channels) * taps + tap];
}

__device__ int padded(int p, int side, Padding pad) {
    if (pad == Padding::replicate) return min(max(0, p), side - 1);
    if (pad == Padding::reflect) return p < 0 ? -p : (p < side ? p : 2 * side - 2 - p);
    return p;
}

__global__ void patches(const float* x, int first, int side, int channels, int kernel, Padding pad,
                        float* dst) {
    __shared__ int starts[49];
    const int taps = kernel * kernel, width = taps * channels;
    const int t = threadIdx.x;
    if (t < taps) {
        const int p = first + blockIdx.x;
        const int u = padded(p % side + t % kernel - kernel / 2, side, pad);
        const int v = padded(p / side + t / kernel - kernel / 2, side, pad);
        starts[t] = u >= 0 && u < side && v >= 0 && v < side ? (v * side + u) * channels : -1;
    }
    __syncthreads();
    dst += blockIdx.x * width;
    for (int i = t; i < width; i += blockDim.x) {
        const int start = starts[i / channels];
        dst[i] = start < 0 ? 0.f : x[start + i % channels];
    }
}

void project(cublasHandle_t handle, int rows, int in, int out, const float* x, const float* w,
             const float* bias, float* y) {
    if (bias) {
        dense(handle, rows, in, out, x, w, bias, y);
    } else {
        const float one = 1, zero = 0;
        check(
            cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &one, w, in, x, in, &zero, y, out));
    }
}

// Only lane zero of the block consumes the result. Sum centered moments in FP64
// to keep small variances accurate even for spatial groups with millions of pixels.
__device__ double2 sum_moments(double2 m) {
    __shared__ double2 warps[threads / 32];
    for (int step = 16; step; step /= 2) {
        m.x += __shfl_down_sync(0xffffffffu, m.x, step);
        m.y += __shfl_down_sync(0xffffffffu, m.y, step);
    }
    if (threadIdx.x % 32 == 0) warps[threadIdx.x / 32] = m;
    __syncthreads();
    if (!threadIdx.x) {
        for (int i = 1; i < threads / 32; ++i) {
            m.x += warps[i].x;
            m.y += warps[i].y;
        }
    }
    return m;
}

__global__ void group_partials(const float* x, int channels, int width, int n, int chunks, double2* sums) {
    const int base = blockIdx.x / chunks * width, start = blockIdx.x % chunks * chunk;
    const double center = x[base];
    double2 m{};
    for (int j = start + threadIdx.x; j < min(n, start + chunk); j += threads) {
        const double d = x[base + j / width * channels + j % width] - center;
        m.x += d;
        m.y += d * d;
    }
    m = sum_moments(m);
    if (!threadIdx.x) sums[blockIdx.x] = m;
}

__global__ void group_stats(const float* x, int width, int n, int chunks, double2* sums, float eps) {
    sums += blockIdx.x * chunks;
    double2 m{};
    for (int i = threadIdx.x; i < chunks; i += threads) {
        m.x += sums[i].x;
        m.y += sums[i].y;
    }
    m = sum_moments(m);
    if (!threadIdx.x) {
        const double mean = m.x / n;
        const double variance = fmax(0., m.y / n - mean * mean);
        sums[0] = make_double2(x[blockIdx.x * width] + mean, 1. / sqrt(variance + eps));
    }
}

__global__ void group_affine(int n, int channels, int width, int chunks, const double2* sums,
                             const float* scale, const float* shift, float* x) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= n) return;
    const int c = i % channels;
    const double2 stats = sums[c / width * chunks];
    const float z = float((x[i] - stats.x) * stats.y);
    x[i] = z * scale[c] + shift[c];
}
} // namespace

void set_budget(std::size_t bytes) {
    if (bytes && bytes < live_bytes) throw std::runtime_error("Vision budget below live map allocations");
    budget_bytes = bytes;
}

Map::Map(int rows, int channels) : rows(rows), channels(channels) {
    if (rows <= 0 || channels <= 0 || size() > max_elements)
        throw std::runtime_error("Invalid vision map: " + std::to_string(rows) + " x " +
                                 std::to_string(channels));
    ptr = device<float>(size());
}

Map::Map(Map&& other) noexcept {
    *this = std::move(other);
}

Map& Map::operator=(Map&& other) noexcept {
    if (this != &other) {
        release_device(ptr, size());
        rows = std::exchange(other.rows, 0);
        channels = std::exchange(other.channels, 0);
        ptr = std::exchange(other.ptr, nullptr);
    }
    return *this;
}

Map::~Map() {
    release_device(ptr, size());
}

int Map::side() const {
    const int s = int(std::sqrt(rows));
    if (!s || s * s != rows)
        throw std::runtime_error("Expected a square vision map, got " + std::to_string(rows) + " rows");
    return s;
}

std::vector<float> Map::host() const {
    std::vector<float> result(size());
    if (ptr) check(cudaMemcpy(result.data(), ptr, size() * sizeof(float), cudaMemcpyDeviceToHost));
    return result;
}

Map upload(std::span<const float> data, int rows, int channels) {
    if (data.size() != std::size_t(rows) * channels) throw std::runtime_error("Vision upload shape mismatch");
    Map result(rows, channels);
    check(cudaMemcpy(result.data(), data.data(), data.size_bytes(), cudaMemcpyHostToDevice));
    return result;
}

void activate(Map& x, Activation mode) {
    if (!x.data()) throw std::runtime_error("Cannot activate an empty vision map");
    activation<<<grid(x.size()), threads>>>(x.size(), x.data(), mode);
    check(cudaGetLastError());
}

Map resize(const Map& image, int side, bool align_corners) {
    const int in = image.side();
    if (side <= 0 || side > max_elements / side) throw std::runtime_error("Invalid vision resize dimension");
    Map y(side * side, image.channels);
    if (in == side) {
        check(cudaMemcpy(y.data(), image.data(), y.size() * sizeof(float), cudaMemcpyDeviceToDevice));
    } else {
        const float scale = align_corners ? (side == 1 ? 0.f : float(in - 1) / (side - 1)) : float(in) / side;
        bilinear<<<grid(y.size()), threads>>>(y.size(), image.data(), y.channels, in, side, scale,
                                              align_corners ? 0.f : .5f, y.data());
        check(cudaGetLastError());
    }
    return y;
}

Map concat(std::initializer_list<const Map*> maps) {
    int channels = 0, rows = 0;
    for (auto x : maps) {
        if (!x || !x->data() || (rows && rows != x->rows) || x->channels > max_elements - channels)
            throw std::runtime_error("Incompatible maps for vision concatenation");
        rows = x->rows;
        channels += x->channels;
    }
    Map y(rows, channels);
    int offset = 0;
    for (auto x : maps) {
        copy_channels<<<grid(x->size()), threads>>>(x->size(), x->channels, channels, x->data(),
                                                    y.data() + offset);
        check(cudaGetLastError());
        offset += x->channels;
    }
    return y;
}

Net::Net(const Weights& weights) : file(weights) {
    check(cublasCreate(&handle));
}

Net::~Net() {
    cublasDestroy(handle);
}

Map Net::param(const std::string& key, const std::vector<std::size_t>& shape) const {
    checkpoint();
    const auto& t = file.at(key);
    if (t.shape != shape) throw std::runtime_error("Unexpected vision tensor shape: " + key);
    if (t.dtype != "F32" && t.dtype != "F16" && t.dtype != "BF16")
        throw std::runtime_error("Unsupported vision tensor dtype " + t.dtype + ": " + key);
    const auto count = t.bytes / (t.dtype == "F32" ? sizeof(float) : sizeof(std::uint16_t));
    if (!count || count > max_elements) throw std::runtime_error("Invalid vision tensor size: " + key);
    const auto channels = shape.empty() ? 1 : shape.back();
    Map result(count / channels, channels);
    auto host = std::make_unique_for_overwrite<std::byte[]>(t.bytes);
    file.read(t, host.get(), t.bytes);
    if (t.dtype == "F32") {
        check(cudaMemcpy(result.data(), host.get(), t.bytes, cudaMemcpyHostToDevice));
    } else {
        auto packed = scratch<std::uint16_t>(count);
        check(cudaMemcpy(packed.get(), host.get(), t.bytes, cudaMemcpyHostToDevice));
        unpack<<<grid(count), threads>>>(count, packed.get(), t.dtype == "BF16", result.data());
        check(cudaGetLastError());
    }
    return result;
}

Map Net::linear(const std::string& name, const Map& x, int out, bool bias) const {
    if (!x.data() || out <= 0) throw std::runtime_error("Invalid vision linear dimensions: " + name);
    const std::size_t ci = x.channels, co = out;
    auto w = param(name + ".weight", {co, ci});
    auto b = bias ? param(name + ".bias", {co}) : Map{};
    Map y(x.rows, out);
    project(handle, x.rows, x.channels, out, x.data(), w.data(), b.data(), y.data());
    return y;
}

Map Net::conv(const std::string& name, const Map& x, int out, int kernel, Padding pad, bool bias) const {
    const int side = x.side();
    if (out <= 0 || (kernel != 1 && kernel != 3 && kernel != 7) ||
        (pad == Padding::reflect && kernel / 2 >= side))
        throw std::runtime_error("Invalid vision convolution dimensions: " + name);
    const std::size_t ci = x.channels, co = out, k = kernel;
    auto w = param(name + ".weight", {co, ci, k, k});
    auto b = bias ? param(name + ".bias", {co}) : Map{};
    Map y(x.rows, out);
    if (kernel == 1) {
        project(handle, x.rows, x.channels, out, x.data(), w.data(), b.data(), y.data());
        return y;
    }
    const int taps = kernel * kernel, width = taps * x.channels;
    Map packed(out, width);
    pack_filters<<<grid(w.size()), threads>>>(w.size(), x.channels, taps, w.data(), packed.data());
    check(cudaGetLastError());
    w = {};
    const int capacity = std::min<std::size_t>(patch_capacity, available() / sizeof(float));
    const int tile = std::min(x.rows, capacity / width);
    if (!tile) throw std::runtime_error("Vision budget cannot fit one convolution patch: " + name);
    Map work(tile, width);
    const int block = std::min(threads, (width + 31) / 32 * 32);
    for (int first = 0; first < x.rows;) {
        const int n = std::min(tile, x.rows - first);
        patches<<<n, block>>>(x.data(), first, side, x.channels, kernel, pad, work.data());
        check(cudaGetLastError());
        project(handle, n, width, out, work.data(), packed.data(), b.data(), y.data() + first * out);
        first += n;
    }
    return y;
}

void Net::group_norm(const std::string& name, Map& x, int groups, float eps) const {
    if (!x.data() || groups <= 0 || x.channels % groups || !std::isfinite(eps) || eps < 0)
        throw std::runtime_error("Invalid vision group normalization: " + name);
    const std::size_t channels = x.channels;
    auto scale = param(name + ".weight", {channels});
    auto shift = param(name + ".bias", {channels});
    const int width = x.channels / groups, n = x.rows * width, chunks = (n + chunk - 1) / chunk;
    auto sums = scratch<double2>(groups * chunks);
    group_partials<<<groups * chunks, threads>>>(x.data(), x.channels, width, n, chunks, sums.get());
    check(cudaGetLastError());
    group_stats<<<groups, threads>>>(x.data(), width, n, chunks, sums.get(), eps);
    check(cudaGetLastError());
    group_affine<<<grid(x.size()), threads>>>(x.size(), x.channels, width, chunks, sums.get(), scale.data(),
                                              shift.data(), x.data());
    check(cudaGetLastError());
}

void Net::layer_norm(const std::string& name, Map& x, float eps) const {
    if (!x.data() || !std::isfinite(eps) || eps < 0)
        throw std::runtime_error("Invalid vision layer normalization: " + name);
    const std::size_t channels = x.channels;
    auto scale = param(name + ".weight", {channels});
    auto shift = param(name + ".bias", {channels});
    normalize(x.rows, x.channels, x.data(), x.data(), eps, shift.data(), scale.data());
}
} // namespace pi3d::vision
