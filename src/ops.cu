#include "ops.hpp"
#include "runtime.hpp"

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace pi3d {
void check(cudaError_t status) {
    if (status == cudaErrorMemoryAllocation) throw BudgetExceeded(cudaGetErrorString(status));
    if (status != cudaSuccess) throw CudaError(cudaGetErrorString(status));
}
void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw CudaError(std::string("cuBLAS: ") + cublasGetStatusString(status));
}

namespace {
constexpr int threads = 256;
int grid(int count) {
    return (count + threads - 1) / threads;
}

template <bool maximum = false> __device__ float reduce(float v) {
    __shared__ float warps[threads / 32];
    const int lane = threadIdx.x % 32;
    for (int i = 16; i; i >>= 1) {
        const float other = __shfl_down_sync(0xffffffffu, v, i);
        v = maximum ? fmaxf(v, other) : v + other;
    }
    // The same block can call reduce twice in a row.
    __syncthreads();
    if (!lane) warps[threadIdx.x / 32] = v;
    __syncthreads();
    v = lane < threads / 32 ? warps[lane] : 0.0f;
    for (int i = threads / 64; i; i >>= 1) {
        const float other = __shfl_down_sync(0xffffffffu, v, i);
        v = maximum ? fmaxf(v, other) : v + other;
    }
    return __shfl_sync(0xffffffffu, v, 0);
}

// Each stored filter has already been rotated. Apply H4^⊗4 / 16 to each
// 256-channel input group, but quantize over the entire activation row.
__global__ void rotate_quantize(int width, const float* x, std::int8_t* q, float* scales) {
    extern __shared__ float row[];
    const int start = blockIdx.x * width;
    for (int j = threadIdx.x; j < width; j += threads)
        row[j] = x[start + j];
    __syncthreads();
    for (int s = 1; s <= 64; s *= 4) {
        for (int j = threadIdx.x; j < width / 4; j += threads) {
            float* p = row + (j / s) * (4 * s) + j % s;
            const float a = p[0], b = p[s], c = p[2 * s], d = p[3 * s];
            p[0] = (a + b) + (c - d);
            p[s] = (a + b) - (c - d);
            p[2 * s] = (a - b) + (c + d);
            p[3 * s] = (c + d) - (a - b);
        }
        __syncthreads();
    }
    float peak = 0.0f;
    for (int j = threadIdx.x; j < width; j += threads)
        peak = fmaxf(peak, fabsf(row[j]));
    const float scale = fmaxf(reduce<true>(peak) / (16.f * 127.f), 1e-30f);
    if (!threadIdx.x) scales[blockIdx.x] = scale;
    for (int j = threadIdx.x; j < width; j += threads)
        q[start + j] = static_cast<std::int8_t>(__float2int_rn(row[j] / (16.f * scale)));
}

__global__ void dequantize(int count, int width, float* y, const float* x_scale, const float* w_scale,
                           const float* bias) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= count) return;
    const int j = i % width;
    // The INT32 accumulator and the FP32 output use the same four bytes per element.
    const int sum = __float_as_int(y[i]);
    // The reference rounds the rescaled product to FP32 before adding the bias.
    // Fusing this add can change the next layer's integer activation codes.
    y[i] = __fmul_rn(static_cast<float>(sum), x_scale[i / width] * w_scale[j]) + bias[j];
}

__global__ void check_rows(int count, int width, const float* x, int* different) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i < count && (!isfinite(x[i]) || __float_as_int(x[i]) != __float_as_int(x[i % width])))
        atomicExch(different, 1);
}

__global__ void bias_activation(int count, int width, float* y, const float* bias, bool silu) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= count) return;
    const float a = y[i] + bias[i % width];
    y[i] = silu ? a / (1.f + expf(-a)) : a;
}

__global__ void layer_norm(int width, const float* x, float* y, float eps, const float* shift,
                           const float* scale, bool adaptive) {
    x += blockIdx.x * width;
    y += blockIdx.x * width;
    float sum = 0.f;
    for (int j = threadIdx.x; j < width; j += threads)
        sum += x[j];
    const float mean = reduce(sum) / width;
    float squares = 0.f;
    for (int j = threadIdx.x; j < width; j += threads) {
        const float d = x[j] - mean;
        squares += d * d;
    }
    const float rs = rsqrtf(reduce(squares) / width + eps);
    for (int j = threadIdx.x; j < width; j += threads) {
        float a = (x[j] - mean) * rs;
        if (scale) a = shift[j] + a * (scale[j] + (adaptive ? 1.f : 0.f));
        y[j] = a;
    }
}

__global__ void residual(int count, float* x, const float* delta, const float* gate, int width) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i < count) x[i] += gate ? gate[i % width] * delta[i] : delta[i];
}

__global__ void gelu_kernel(int count, float* x) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= count) return;
    const float a = x[i];
    x[i] = .5f * a * (1.f + tanhf(.7978845608028654f * (a + .044715f * a * a * a)));
}
} // namespace

std::size_t linear_workspace(int rows, int inputs) {
    return static_cast<std::size_t>(rows) * (inputs + sizeof(float));
}

void convrot_linear(cublasHandle_t handle, int rows, int inputs, int outputs, const float* x,
                    const std::int8_t* weights, const float* scales, const float* bias, float* y,
                    void* scratch) {
    auto* q = static_cast<std::int8_t*>(scratch);
    auto* row_scales = reinterpret_cast<float*>(q + rows * inputs);
    rotate_quantize<<<rows, threads, inputs * sizeof(float)>>>(inputs, x, q, row_scales);
    check(cudaGetLastError());
    const int one = 1, zero = 0;
    check(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, outputs, rows, inputs, &one, weights, CUDA_R_8I,
                       inputs, q, CUDA_R_8I, inputs, &zero, y, CUDA_R_32I, outputs, CUBLAS_COMPUTE_32I,
                       CUBLAS_GEMM_DEFAULT));
    dequantize<<<grid(rows * outputs), threads>>>(rows * outputs, outputs, y, row_scales, scales, bias);
    check(cudaGetLastError());
}

void dense(cublasHandle_t handle, int rows, int inputs, int outputs, const float* x, const float* weights,
           const float* bias, float* y, bool silu) {
    const float one = 1, zero = 0;
    check(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, outputs, rows, inputs, &one, weights, inputs, x,
                      inputs, &zero, y, outputs));
    bias_activation<<<grid(rows * outputs), threads>>>(rows * outputs, outputs, y, bias, silu);
    check(cudaGetLastError());
}

void transpose(cublasHandle_t handle, int rows, int cols, const float* x, float* out) {
    const float one = 1, zero = 0;
    check(
        cublasSgeam(handle, CUBLAS_OP_T, CUBLAS_OP_T, rows, cols, &one, x, cols, &zero, x, cols, out, rows));
}

void normalize(int rows, int width, const float* x, float* y, float eps, const float* shift,
               const float* scale, bool adaptive) {
    layer_norm<<<rows, threads>>>(width, x, y, eps, shift, scale, adaptive);
    check(cudaGetLastError());
}
void add(int count, float* x, const float* delta, const float* gate, int width) {
    residual<<<grid(count), threads>>>(count, x, delta, gate, width);
    check(cudaGetLastError());
}
std::vector<float> uniform_row(int rows, int width, const float* x, void* scratch) {
    auto* flag = static_cast<int*>(scratch);
    check(cudaMemsetAsync(flag, 0, sizeof(int)));
    check_rows<<<grid(rows * width), threads>>>(rows * width, width, x, flag);
    check(cudaGetLastError());
    int different;
    check(cudaMemcpy(&different, flag, sizeof(int), cudaMemcpyDeviceToHost));
    if (different) return {};
    std::vector<float> row(width);
    check(cudaMemcpy(row.data(), x, width * sizeof(float), cudaMemcpyDeviceToHost));
    return row;
}

void add_bias(int rows, int width, float* x, const float* bias) {
    bias_activation<<<grid(rows * width), threads>>>(rows * width, width, x, bias, false);
    check(cudaGetLastError());
}

void gelu(int count, float* x) {
    gelu_kernel<<<grid(count), threads>>>(count, x);
    check(cudaGetLastError());
}
} // namespace pi3d
