#include "kernels/vision.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace pi3d::vision {
namespace {
constexpr int qk_dim = 64, value_dim = 256;
constexpr int branch_width = 2 * qk_dim, branch_values = 2 * value_dim;
constexpr int channels = 4 * value_dim;
constexpr int window = 9 * 9;

// The two spatial axes use the same learned frequencies on a square image.
__global__ void rotations(const float* periods, int side, float* phase) {
    const int p = blockIdx.x, i = threadIdx.x;
    const float position = (2.f * p + 1.f) / side - 1.f;
    float s, c;
    sincosf((2.f * CUDART_PI_F * position) / periods[i], &s, &c);
    phase[p * 32 + i] = c;
    phase[p * 32 + i + 16] = s;
}

__device__ float pooled(const float* p, int pitch, int stride) {
    if (stride == 1) return p[0];
    return (p[0] + p[branch_width] + p[pitch] + p[pitch + branch_width]) * .25f;
}

// A warp rotates both heads at one output pixel. Pooling precedes the rotation;
// without downsampling each lane can replace its own pairs in the encoder map.
__global__ void embed(const float* image, const float* phase, int side, int stride, float* q) {
    const int x = blockIdx.x * blockDim.y + threadIdx.y, y = blockIdx.y;
    const int lane = threadIdx.x;
    const int r = (lane < 16 ? y : x) * 32 + lane % 16;
    const float c = phase[r], s = phase[r + 16];
    const int pitch = side * stride * branch_width;
    image += stride * (y * pitch + x * branch_width) + lane;
    q += (y * side + x) * branch_width + lane;
    for (int j = 0; j < branch_width; j += qk_dim) {
        const float a = pooled(image + j, pitch, stride);
        const float b = pooled(image + j + 32, pitch, stride);
        q[j] = a * c - b * s;
        q[j + 32] = b * c + a * s;
    }
}

Map queries(const Net& net, const Map& image, const Map& phase, int kernel) {
    const std::string prefix = kernel == 1 ? "naf.image_encoder.encoder." : "naf.image_encoder.sem_encoder.";
    Map x = net.conv(prefix + "0", image, branch_width, kernel, Padding::reflect);
    for (int block = 1; block <= 2; ++block) {
        const auto layer = prefix + std::to_string(block);
        for (int i = 1; i <= 2; ++i) {
            net.group_norm(layer + ".norm" + std::to_string(i), x, 8);
            activate(x, Activation::silu);
            x = net.conv(layer + ".conv" + std::to_string(i), x, branch_width, kernel, Padding::reflect);
        }
    }
    const int side = phase.rows, stride = image.side() / side;
    Map smaller;
    if (stride != 1) smaller = Map(side * side, branch_width);
    embed<<<dim3(side / 8, side), dim3(32, 8)>>>(x.data(), phase.data(), side, stride,
                                                 stride == 1 ? x.data() : smaller.data());
    check(cudaGetLastError());
    if (stride == 1) return x;
    return smaller;
}

__global__ void pool_keys(const float* q, int side, int tile, float* k) {
    const int x = blockIdx.x, y = blockIdx.y, c = threadIdx.x;
    q += (y * side + x) * tile * branch_width + c;
    float sum = 0.f;
    for (int dy = 0; dy < tile; ++dy)
        for (int dx = 0; dx < tile; ++dx)
            sum += q[(dy * side + dx) * branch_width];
    k[(y * gridDim.x + x) * branch_width + c] = sum / (tile * tile);
}

__device__ float dot(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

// One warp handles one HR neighbor. Each group of eight lanes scores one key.
__device__ void attention_weights(const float* q, const float* k, int x, int y, int patches, int* tokens,
                                  float* weights) {
    const int lane = threadIdx.x, part = lane % 8;
    const auto* query = reinterpret_cast<const float4*>(q) + part;
    const float4 a = query[0], b = query[8];
    for (int base = 0; base < window; base += 4) {
        const int j = base + lane / 8;
        const int px = x + j % 9 - 4, py = y + j / 9 - 4;
        int token = -1;
        float score = 0.f;
        if (j < window && unsigned(px) < unsigned(patches) && unsigned(py) < unsigned(patches)) {
            token = py * patches + px;
            const auto* key = reinterpret_cast<const float4*>(k + token * branch_width) + part;
            score = dot(a, key[0]) + dot(b, key[8]);
        }
        for (int step = 4; step; step /= 2)
            score += __shfl_down_sync(0xffffffffu, score, step, 8);
        if (!part && j < window) {
            tokens[j] = token;
            weights[j] = score * .125f;
        }
    }
    __syncwarp();
    // A zero-padded K contributes a zero logit, not a masked-out position.
    float peak = -CUDART_INF_F;
    for (int j = lane; j < window; j += 32)
        peak = fmaxf(peak, weights[j]);
    for (int step = 16; step; step /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
    float sum = 0.f;
    for (int j = lane; j < window; j += 32) {
        weights[j] = expf(weights[j] - peak);
        sum += weights[j];
    }
    for (int step = 16; step; step /= 2)
        sum += __shfl_xor_sync(0xffffffffu, sum, step);
    for (int j = lane; j < window; j += 32)
        weights[j] /= sum;
}

__device__ float rounded(float v) {
    return __half2float(__float2half_rn(v));
}

__device__ float pixel(float uv, int side) {
    return fminf(fmaxf(((rounded(uv) + 1.f) * side - 1.f) * .5f, 0.f), float(side - 1));
}

__global__ void sample(const float* q, const float* k, const float* v, int side, int patches,
                       const float* grid, float* out) {
    __shared__ int tokens[4][window];
    __shared__ float weights[4][window];
    const int point = blockIdx.x, head = blockIdx.y, corner = threadIdx.y;
    const float x = pixel(grid[point * 2], side), y = pixel(grid[point * 2 + 1], side);
    const int ix = min(int(x) + (corner & 1), side - 1);
    const int iy = min(int(y) + (corner >> 1), side - 1);
    const int tile = side / patches;
    attention_weights(q + (iy * side + ix) * branch_width + head * qk_dim, k + head * qk_dim, ix / tile,
                      iy / tile, patches, tokens[corner], weights[corner]);
    __syncthreads();

    // Four HR pixels usually share an LR window. Reuse the value load but keep
    // four accumulators so the simulated F16 map is rounded before filtering.
    const int c = head * value_dim + 2 * (corner * 32 + threadIdx.x);
    float2 values[4] = {};
    for (int j = 0; j < window; ++j) {
        int previous = -1;
        float2 value{};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = tokens[i][j];
            if (t < 0) continue;
            if (t != previous) {
                value = *reinterpret_cast<const float2*>(v + t * channels + c);
                previous = t;
            }
            values[i].x += weights[i][j] * value.x;
            values[i].y += weights[i][j] * value.y;
        }
    }
    const float fx = x - int(x), fy = y - int(y);
    float2 result{};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float w = (i & 1 ? fx : 1.f - fx) * (i & 2 ? fy : 1.f - fy);
        result.x += w * rounded(values[i].x);
        result.y += w * rounded(values[i].y);
    }
    *reinterpret_cast<float2*>(out + point * branch_values + c) =
        make_float2(rounded(result.x), rounded(result.y));
}
} // namespace

std::vector<float> naf(const Net& net, const Map& composite, const Map& dino, int output_side,
                       std::span<const UV> grid) {
    const int side = composite.side(), patches = side / 16;
    if (composite.channels != 3 || (side != 512 && side != 1024) ||
        (output_side != 512 && output_side != side) || dino.channels != channels ||
        dino.rows != 5 + patches * patches)
        throw std::invalid_argument(
            "NAF requires matching 512/1024 RGB and DINOv3 maps and a 512 or native output");
    if (grid.empty()) return {};

    Map phase(output_side, 32);
    auto periods = net.param("naf.image_encoder.rope.periods", {16});
    rotations<<<output_side, 16>>>(periods.data(), output_side, phase.data());
    check(cudaGetLastError());
    static_assert(sizeof(UV) == sizeof(float) * 2);
    Map points(grid.size(), 2);
    check(cudaMemcpy(points.data(), grid.data(), grid.size_bytes(), cudaMemcpyHostToDevice));
    const int batch = std::min(8192, points.rows);
    Map samples(batch, branch_values);
    std::vector<float> result(grid.size() * channels);

    // Concatenation splits exactly at a head boundary, so finish one branch
    // before allocating the other. No dense 1024-channel output is needed.
    for (int branch = 0; branch < 2; ++branch) {
        auto q = queries(net, composite, phase, branch ? 3 : 1);
        Map k(patches * patches, branch_width);
        pool_keys<<<dim3(patches, patches), branch_width>>>(q.data(), output_side, output_side / patches,
                                                            k.data());
        check(cudaGetLastError());
        const auto* v = dino.data() + 5 * channels + branch * branch_values;
        for (int start = 0; start < points.rows; start += batch) {
            const int n = std::min(batch, points.rows - start);
            sample<<<dim3(n, 2), dim3(32, 4)>>>(q.data(), k.data(), v, output_side, patches,
                                                points.data() + 2 * start, samples.data());
            check(cudaGetLastError());
            constexpr auto pitch = branch_values * sizeof(float);
            check(cudaMemcpy2D(result.data() + std::size_t(start) * channels + branch * branch_values,
                               channels * sizeof(float), samples.data(), pitch, pitch, n,
                               cudaMemcpyDeviceToHost));
        }
    }
    return result;
}
} // namespace pi3d::vision
