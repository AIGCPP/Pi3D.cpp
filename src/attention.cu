#include "attention.hpp"

#include <cub/block/block_reduce.cuh>
#include <cuda/functional>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cfloat>
#include <cmath>
#include <stdexcept>
#include <string>

namespace pi3d {
namespace {

constexpr int tokens = 16 * 16 * 16;
constexpr int heads = 12;
constexpr int dim = 128;
constexpr int width = heads * dim;
constexpr int threads = 256;

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

void check(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": " + cublasGetStatusString(status));
}

// Tile only Q, so each row sees all keys. Halving keeps the last tile full
// and limits the score matrix to 1M floats per head (48 MiB total).
int tile_rows(int keys) {
    if (keys < 1 || keys > tokens) throw std::invalid_argument("attention requires 1..4096 context tokens");
    int rows = tokens;
    while (rows * keys > 1024 * 1024)
        rows /= 2;
    return rows;
}

__device__ void rotate(float& x, float& y, int token, int pair) {
    constexpr int frequencies = dim / 2 / 3;
    if (pair >= 3 * frequencies) return; // The final pair has zero phase.
    const int axis = pair / frequencies;
    const int coord = (token >> (4 * (2 - axis))) & 15; // token = 256*x + 16*y + z
    const float freq = 1.0f / powf(10000.0f, float(pair % frequencies) / frequencies);
    float s, c;
    sincosf(coord * freq, &s, &c);
    const float a = x;
    x = a * c - y * s;
    y = a * s + y * c;
}

// One warp per head, two adjacent pairs per lane, with no reduction across heads.
__global__ void prepare(float* data, int pitch, const float* gamma, bool rotary) {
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
        rotate(a, b, blockIdx.x, threadIdx.x);
        rotate(c, d, blockIdx.x, threadIdx.x + 32);
    }
    p[0] = a;
    p[1] = b;
    p[64] = c;
    p[65] = d;
}

// Keep one complete row in registers across both reductions.
template <int Items> __global__ void softmax(float* scores, int keys) {
    using Reduce = cub::BlockReduce<float, threads>;
    __shared__ Reduce::TempStorage storage;
    __shared__ float peak, reciprocal;
    float* row = scores + blockIdx.x * keys;
    float values[Items];
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int j = threadIdx.x + i * threads;
        values[i] = j < keys ? row[j] : -CUDART_INF_F;
    }
    const float maximum = Reduce(storage).Reduce(values, cuda::maximum<>{});
    if (threadIdx.x == 0) peak = maximum;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Items; ++i)
        values[i] = expf(values[i] - peak);
    const float sum = Reduce(storage).Sum(values);
    if (threadIdx.x == 0) reciprocal = 1.0f / sum;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int j = threadIdx.x + i * threads;
        if (j < keys) row[j] = values[i] * reciprocal;
    }
}

} // namespace

std::size_t attention_workspace(int context_tokens) {
    return sizeof(float) * heads * tile_rows(context_tokens) * context_tokens;
}

void attention(cublasHandle_t handle, float* query, float* key_value, int context_tokens,
               const float* gamma_q, const float* gamma_k, float* out, void* scratch) {
    const bool self = key_value == nullptr;
    if (self && context_tokens != tokens)
        throw std::invalid_argument("self-attention requires 4096 context tokens");
    const int rows = tile_rows(context_tokens);
    const int q_pitch = self ? 3 * width : width;
    const int kv_pitch = self ? 3 * width : 2 * width;
    float* key = self ? query + width : key_value;
    const float* value = key + width;
    auto* scores = static_cast<float*>(scratch);
    const int score_stride = rows * context_tokens;
    cudaStream_t stream;
    check(cublasGetStream(handle, &stream), "attention stream");
    prepare<<<tokens, dim3(32, heads), 0, stream>>>(query, q_pitch, gamma_q, self);
    check(cudaGetLastError(), "attention Q normalization");
    prepare<<<context_tokens, dim3(32, heads), 0, stream>>>(key, kv_pitch, gamma_k, self);
    check(cudaGetLastError(), "attention K normalization");

    const float scale = 1.0f / std::sqrt(float(dim));
    const float zero = 0.0f, one = 1.0f;
    for (int start = 0; start < tokens; start += rows) {
        // Column-major views: K^T Q gives [keys,rows] per head. The batch
        // stride steps between heads, the leading dimensions between tokens.
        check(cublasSgemmStridedBatched(handle, CUBLAS_OP_T, CUBLAS_OP_N, context_tokens, rows, dim, &scale,
                                        key, kv_pitch, dim, query + start * q_pitch, q_pitch, dim, &zero,
                                        scores, context_tokens, score_stride, heads),
              "attention scores");
        if (context_tokens <= threads)
            softmax<1><<<rows * heads, threads, 0, stream>>>(scores, context_tokens);
        else if (context_tokens <= 4 * threads)
            softmax<4><<<rows * heads, threads, 0, stream>>>(scores, context_tokens);
        else
            softmax<16><<<rows * heads, threads, 0, stream>>>(scores, context_tokens);
        check(cudaGetLastError(), "attention softmax");
        check(cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, dim, rows, context_tokens, &one,
                                        value, kv_pitch, dim, scores, context_tokens, score_stride, &zero,
                                        out + start * width, width, dim, heads),
              "attention values");
    }
}

} // namespace pi3d
