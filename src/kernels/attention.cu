#include "attention.hpp"
#include "maximum.cuh"
#include "runtime/runtime.hpp"

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace pi3d {
namespace {

constexpr int dense_tokens = 16 * 16 * 16;
constexpr int max_tokens = 65536;
constexpr int heads = 12;
constexpr int dim = 128;
constexpr int width = heads * dim;
constexpr int threads = 256;

void check(cudaError_t status, const char* operation) {
    if (status == cudaErrorMemoryAllocation) throw BudgetExceeded(std::string(operation) + ": out of memory");
    if (status != cudaSuccess) throw CudaError(std::string(operation) + ": " + cudaGetErrorString(status));
}

void check(cublasStatus_t status, const char* operation) {
    if (status == CUBLAS_STATUS_SUCCESS) return;
    const auto pending = cudaGetLastError();
    std::string error =
        std::string(operation) + ": " + cublasGetStatusName(status) + ": " + cublasGetStatusString(status);
    if (pending != cudaSuccess) error += std::string("; CUDA: ") + cudaGetErrorString(pending);
    if (status == CUBLAS_STATUS_ALLOC_FAILED || pending == cudaErrorMemoryAllocation)
        throw BudgetExceeded(error);
    throw CudaError(error);
}

struct Tile {
    int rows, batch, pitch;
};

// Trade parallel heads for more queries per K/V read on long sparse sequences.
// Align the row starts without padding the keys seen by either GEMM or softmax.
Tile layout(int queries, int keys, std::size_t available = 0) {
    if (queries < 1 || queries > max_tokens || keys < 1 || keys > max_tokens)
        throw std::invalid_argument("attention requires 1..65536 query and context tokens");
    constexpr std::size_t max_scores = (64 * 1024 * 1024) / sizeof(float);
    if (keys > 8192 && queries >= 256) {
        constexpr int batch = 2;
        const int pitch = (keys + 31) & ~31;
        // Use complete 128-query tiles. More queries per pair expose parallelism in
        // the value product without partitioning the reduction over keys.
        const auto rows = (std::max(max_scores, available) / batch / pitch / 128) * 128;
        return {static_cast<int>(std::min<std::size_t>(rows, queries)), batch, pitch};
    }
    const int capacity = keys <= dense_tokens ? 1024 * 1024 : max_scores / heads;
    int rows = max_tokens;
    while (rows > capacity / keys)
        rows /= 2;
    return {std::min(rows, queries), heads, keys};
}

__device__ void rotate(float& x, float& y, int token, int pair, const int* xyz) {
    constexpr int frequencies = dim / 2 / 3;
    if (pair >= 3 * frequencies) return; // The final pair has zero phase.
    const int axis = pair / frequencies;
    const int coord = xyz ? xyz[3 * token + axis] : (token >> (4 * (2 - axis))) & 15;
    const float freq = 1.0f / powf(10000.0f, float(pair % frequencies) / frequencies);
    float s, c;
    sincosf(coord * freq, &s, &c);
    const float a = x;
    x = a * c - y * s;
    y = a * s + y * c;
}

// One warp per head, two adjacent pairs per lane, with no reduction across heads.
__global__ void prepare(float* data, int pitch, const float* gamma, bool rotary, const int* xyz) {
    const int offset = threadIdx.y * dim + 2 * threadIdx.x;
    float* p = data + blockIdx.x * pitch + offset;
    gamma += offset;
    float a = p[0], b = p[1], c = p[64], d = p[65];
    float squares = a * a + b * b + c * c + d * d;
    for (int step = 16; step; step /= 2)
        squares += __shfl_xor_sync(0xffffffffu, squares, step);
    const float scale = rsqrtf(squares / dim + FLT_EPSILON);
    a = a * scale * gamma[0];
    b = b * scale * gamma[1];
    c = c * scale * gamma[64];
    d = d * scale * gamma[65];
    if (rotary) {
        rotate(a, b, blockIdx.x, threadIdx.x, xyz);
        rotate(c, d, blockIdx.x, threadIdx.x + 32, xyz);
    }
    p[0] = a;
    p[1] = b;
    p[64] = c;
    p[65] = d;
}

// Read the most recently written scores first. A panel spans only part of a
// head, but successive heads still start a full value tile apart.
__device__ float* score_row(float* scores, int pitch, int rows) {
    const int head = gridDim.y - 1 - blockIdx.y;
    const int row = gridDim.x - 1 - blockIdx.x;
    return scores + (std::size_t(head) * rows + row) * pitch;
}

// Keep one complete row in registers across both reductions.
template <int Items> __global__ void softmax(float* scores, int keys, int pitch, int rows) {
    using Reduce = cub::BlockReduce<float, threads>;
    __shared__ Reduce::TempStorage storage;
    __shared__ float peak, reciprocal;
    float* row = score_row(scores, pitch, rows);
    // Preserve the per-lane scan of softmax_long for rows that used to spill to the score
    // tile. CUB's array reduction can regroup small weights and change the next INT8 codes.
    constexpr bool scan = Items > 64;
    float values[Items];
    float high = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int j = threadIdx.x + i * threads;
        values[i] = j < keys ? row[j] : -CUDART_INF_F;
        if constexpr (scan) high = fmaxf(high, values[i]);
    }
    const float maximum = scan ? Reduce(storage).Reduce(high, Maximum{})
                               : Reduce(storage).Reduce(values, Maximum{});
    if (threadIdx.x == 0) peak = maximum;
    __syncthreads();
    float subtotal = 0.f;
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        values[i] = expf(values[i] - peak);
        if constexpr (scan) subtotal += values[i];
    }
    const float sum = scan ? Reduce(storage).Sum(subtotal) : Reduce(storage).Sum(values);
    if (threadIdx.x == 0) reciprocal = 1.0f / sum;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int j = threadIdx.x + i * threads;
        if (j < keys) row[j] = values[i] * reciprocal;
    }
}

// Very long rows cannot fit in registers. Reuse the score tile for the
// unnormalized exponentials rather than allocating a second matrix.
__global__ void softmax_long(float* scores, int keys, int pitch, int rows) {
    using Reduce = cub::BlockReduce<float, threads>;
    __shared__ Reduce::TempStorage storage;
    __shared__ float peak, reciprocal;
    float* row = score_row(scores, pitch, rows);
    float high = -CUDART_INF_F;
    for (int j = threadIdx.x; j < keys; j += threads)
        high = fmaxf(high, row[j]);
    const float maximum = Reduce(storage).Reduce(high, Maximum{});
    if (threadIdx.x == 0) peak = maximum;
    __syncthreads();
    float subtotal = 0.0f;
    for (int j = threadIdx.x; j < keys; j += threads) {
        const float weight = expf(row[j] - peak);
        row[j] = weight;
        subtotal += weight;
    }
    const float sum = Reduce(storage).Sum(subtotal);
    if (threadIdx.x == 0) reciprocal = 1.0f / sum;
    __syncthreads();
    for (int j = threadIdx.x; j < keys; j += threads)
        row[j] *= reciprocal;
}

__device__ void accumulate(float4& sum, float p, float4 v) {
    sum.x = __fmaf_rn(p, v.x, sum.x);
    sum.y = __fmaf_rn(p, v.y, sum.y);
    sum.z = __fmaf_rn(p, v.z, sum.z);
    sum.w = __fmaf_rn(p, v.w, sum.w);
}

// One block owns a square of queries and channels in a single head. Split
// the output, not the key reduction: partial sums change the next INT8 codes.
constexpr int value_threads = 128;
template <int side>
__global__ __launch_bounds__(value_threads, 4) void self_values(const float* scores, int pitch,
                                                               const float* values, int keys, float* out,
                                                               int rows) {
    constexpr int columns = side / 4, lanes = value_threads / columns, count = side / lanes;
    constexpr int loads = side * 32 / (4 * value_threads);
    __shared__ float4 probabilities[side][9]; // Eight quartets and one for bank padding.
    __shared__ float4 vectors[32][columns];
    const int x = threadIdx.x % columns, y = threadIdx.x / columns;
    const int first = blockIdx.y * side;
    const int channel = blockIdx.z * dim + blockIdx.x * side + 4 * x;
    scores += std::size_t(blockIdx.z) * rows * pitch;
    const auto* v = reinterpret_cast<const float4*>(values + channel);
    constexpr int stride = 3 * width / 4;
    float4 sums[count]{};
    float4 p[loads], u[loads];
    const int q = threadIdx.x / 8, col = threadIdx.x % 8;
    auto load = [&](int key) {
#pragma unroll
        for (int i = 0; i < loads; ++i) {
            const int row = min(first + q + i * 16, rows - 1);
            const auto* s = scores + std::size_t(row) * pitch + key + 4 * col;
            p[i] = pitch % 4 ? float4{s[0], s[1], s[2], s[3]} : *reinterpret_cast<const float4*>(s);
            u[i] = v[(key + y + i * lanes) * stride];
        }
    };
    load(0);
    const int full = keys / 32 * 32;
    for (int key = 0; key < full; key += 32) {
#pragma unroll
        for (int i = 0; i < loads; ++i) {
            probabilities[q + 16 * i][col] = p[i];
            vectors[y + lanes * i][x] = u[i];
        }
        __syncthreads();
        // Fetch the next strip while consuming this one, without a second shared tile.
        if (key + 32 < full) load(key + 32);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#pragma unroll
            for (int i = 0; i < count; ++i) {
                const auto s = probabilities[y + lanes * i][j];
                accumulate(sums[i], s.x, vectors[4 * j][x]);
                accumulate(sums[i], s.y, vectors[4 * j + 1][x]);
                accumulate(sums[i], s.z, vectors[4 * j + 2][x]);
                accumulate(sums[i], s.w, vectors[4 * j + 3][x]);
            }
        }
        __syncthreads();
    }
    // Score padding is uninitialized, and the last key may end mid-quartet.
    for (int key = full; key < keys; ++key) {
        const float4 val = v[key * stride];
#pragma unroll
        for (int i = 0; i < count; ++i) {
            const int row = first + y + lanes * i;
            if (row < rows) accumulate(sums[i], scores[std::size_t(row) * pitch + key], val);
        }
    }
#pragma unroll
    for (int i = 0; i < count; ++i) {
        const int row = first + y + lanes * i;
        if (row < rows) *reinterpret_cast<float4*>(out + row * width + channel) = sums[i];
    }
}

} // namespace

std::size_t attention_workspace(int query_tokens, int context_tokens) {
    const auto [rows, batch, pitch] = layout(query_tokens, context_tokens);
    return sizeof(float) * batch * rows * pitch;
}

void attention(cublasHandle_t handle, float* query, float* key_value, int query_tokens, int context_tokens,
               const int* xyz, const float* gamma_q, const float* gamma_k, float* out,
               std::span<float> scratch) {
    const bool self = key_value == nullptr;
    const auto [tile, batch, pitch] = layout(query_tokens, context_tokens, self ? scratch.size() : 0);
    if (scratch.size() < std::size_t(tile) * batch * pitch)
        throw std::invalid_argument("attention workspace too small");
    if (self && query_tokens != context_tokens)
        throw std::invalid_argument("self-attention requires equal query and context lengths");
    if (self && !xyz && query_tokens != dense_tokens)
        throw std::invalid_argument("sparse self-attention requires grid coordinates");
    if (!self && xyz) throw std::invalid_argument("cross-attention does not use grid coordinates");
    const int q_pitch = self ? 3 * width : width;
    const int kv_pitch = self ? 3 * width : 2 * width;
    float* key = self ? query + width : key_value;
    const float* value = key + width;
    auto* scores = scratch.data();
    // Short sequences favor cuBLAS. The vectorized path needs aligned bases;
    // individual score rows can still have an odd pitch.
    const auto bases = reinterpret_cast<std::uintptr_t>(value) | reinterpret_cast<std::uintptr_t>(out) |
                       reinterpret_cast<std::uintptr_t>(scores);
    const bool tiled = self && context_tokens > 2048 && bases % alignof(float4) == 0;
    cudaStream_t stream;
    check(cublasGetStream(handle, &stream), "attention stream");
    prepare<<<query_tokens, dim3(32, heads), 0, stream>>>(query, q_pitch, gamma_q, self, xyz);
    check(cudaGetLastError(), "attention Q normalization");
    prepare<<<context_tokens, dim3(32, heads), 0, stream>>>(key, kv_pitch, gamma_k, self, xyz);
    check(cudaGetLastError(), "attention K normalization");

    const float scale = 1.0f / std::sqrt(float(dim));
    const float zero = 0.0f, one = 1.0f;
    auto product = [&](int offset, int start, int rows, int batch) {
        const long long score_stride = 1LL * rows * pitch;
        // Normalize K^T Q in cache-sized panels without shrinking the value product.
        // Short tiles already fit; below 10K keys, 128 rows per head underfill the GPU.
        int panel = rows;
        if (batch == 2 && rows > 1024) panel = context_tokens > 10240 ? 128 : 384;
        for (int first = 0; first < rows;) {
            // Fold a short tail into the last panel: a tiny GEMM can round differently.
            const int count = rows - first < panel + 128 ? rows - first : panel;
            float* part = scores + std::size_t(first) * pitch;
            check(cublasSgemmStridedBatched(handle, CUBLAS_OP_T, CUBLAS_OP_N, context_tokens, count, dim,
                                            &scale, key + offset, kv_pitch, dim,
                                            query + (start + first) * q_pitch + offset, q_pitch, dim, &zero,
                                            part, pitch, score_stride, batch),
                  "attention scores");
            const dim3 grid(count, batch);
            if (context_tokens <= threads)
                softmax<1><<<grid, threads, 0, stream>>>(part, context_tokens, pitch, rows);
            else if (context_tokens <= 4 * threads)
                softmax<4><<<grid, threads, 0, stream>>>(part, context_tokens, pitch, rows);
            else if (context_tokens <= 8 * threads)
                softmax<8><<<grid, threads, 0, stream>>>(part, context_tokens, pitch, rows);
            else if (context_tokens <= 16 * threads)
                softmax<16><<<grid, threads, 0, stream>>>(part, context_tokens, pitch, rows);
            else if (context_tokens <= 32 * threads)
                softmax<32><<<grid, threads, 0, stream>>>(part, context_tokens, pitch, rows);
            else if (context_tokens <= 64 * threads)
                softmax<64><<<grid, threads, 0, stream>>>(part, context_tokens, pitch, rows);
            else if (context_tokens <= 96 * threads)
                softmax<96><<<grid, threads, 0, stream>>>(part, context_tokens, pitch, rows);
            else if (context_tokens <= 128 * threads)
                softmax<128><<<grid, threads, 0, stream>>>(part, context_tokens, pitch, rows);
            else
                softmax_long<<<grid, threads, 0, stream>>>(part, context_tokens, pitch, rows);
            check(cudaGetLastError(), "attention softmax");
            first += count;
        }
        if (tiled && rows >= 64) {
            // Compact scratch and short final tiles need more independent blocks.
            if (rows <= 1024)
                self_values<32><<<dim3(dim / 32, (rows + 31) / 32, batch), value_threads, 0, stream>>>(
                    scores, pitch, value + offset, context_tokens, out + start * width + offset, rows);
            else
                self_values<64><<<dim3(dim / 64, (rows + 63) / 64, batch), value_threads, 0, stream>>>(
                    scores, pitch, value + offset, context_tokens, out + start * width + offset, rows);
            check(cudaGetLastError(), "self-attention values");
            return;
        }
        check(cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, dim, rows, context_tokens, &one,
                                        value + offset, kv_pitch, dim, scores, pitch, score_stride, &zero,
                                        out + start * width + offset, width, dim, batch),
              "attention values");
    };

    // Reuse the idle MLP span to read a pair of image heads once for all complete tiles.
    // Keep the original GEMM shape for the tail: very short products can round differently.
    const int whole = query_tokens / tile * tile;
    int first = 0;
    if (!self && context_tokens > dense_tokens && batch == heads && whole / tile > heads / 2 &&
        std::size_t(whole) * 2 * pitch <= scratch.size()) {
        for (int offset = 0; offset < width; offset += 2 * dim)
            product(offset, 0, whole, 2);
        first = whole;
    }
    for (int offset = 0; offset < width; offset += batch * dim)
        for (int start = first; start < query_tokens; start += tile)
            product(offset, start, std::min(tile, query_tokens - start), batch);
}

} // namespace pi3d
