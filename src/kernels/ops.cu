#include "ops.hpp"
#include "runtime/runtime.hpp"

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
    __shared__ float warps[32];
    const int lane = threadIdx.x % 32;
    for (int i = 16; i; i >>= 1) {
        const float other = __shfl_down_sync(0xffffffffu, v, i);
        v = maximum ? fmaxf(v, other) : v + other;
    }
    // The same block can call reduce twice in a row.
    __syncthreads();
    if (!lane) warps[threadIdx.x / 32] = v;
    __syncthreads();
    v = lane < blockDim.x / 32 ? warps[lane] : 0.0f;
    for (int i = 16; i; i >>= 1) {
        const float other = __shfl_down_sync(0xffffffffu, v, i);
        v = maximum ? fmaxf(v, other) : v + other;
    }
    return __shfl_sync(0xffffffffu, v, 0);
}

// Within four lanes the H4 outputs are the local pair sum +/- the other pair's
// difference. These two shuffles preserve the original FP32 parenthesization.
__device__ float butterfly(float x, int stride) {
    const float peer = __shfl_xor_sync(0xffffffffu, x, stride);
    const bool odd = threadIdx.x & stride;
    const float diff = odd ? peer - x : x - peer;
    const float other = __shfl_xor_sync(0xffffffffu, diff, 2 * stride);
    return odd ? (x + peer) - other : (x + peer) + other;
}

__device__ float4 rotate_quartet(float4 v) {
    const float a = (v.x + v.y) + (v.z - v.w);
    const float b = (v.x + v.y) - (v.z - v.w);
    const float c = (v.x - v.y) + (v.z + v.w);
    const float d = (v.z + v.w) - (v.x - v.y);
    return {butterfly(butterfly(a, 1), 4), butterfly(butterfly(b, 1), 4), butterfly(butterfly(c, 1), 4),
            butterfly(butterfly(d, 1), 4)};
}

// The high bit of the final radix-four digit selects the register, the low bit selects the half warp.
__device__ void rotate_halves(float& a, float& b) {
    const float u = __shfl_xor_sync(0xffffffffu, a, 16);
    const float v = __shfl_xor_sync(0xffffffffu, b, 16);
    const float low = (a + u) + (b - v);
    b = (b + v) + (a - u);
    a = low;
}

__device__ float peak4(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

__device__ char4 quantize4(float4 v, float divisor) {
    return {std::int8_t(__float2int_rn(v.x / divisor)), std::int8_t(__float2int_rn(v.y / divisor)),
            std::int8_t(__float2int_rn(v.z / divisor)), std::int8_t(__float2int_rn(v.w / divisor))};
}

// Each warp rotates one 256-channel group. Only the quantization scale spans the whole row.
__device__ void quantize_group(int i, float4 a, float4 b, char4* q, float* scales) {
    a = rotate_quartet(a);
    b = rotate_quartet(b);
    rotate_halves(a.x, b.x);
    rotate_halves(a.y, b.y);
    rotate_halves(a.z, b.z);
    rotate_halves(a.w, b.w);
    const float peak = reduce<true>(fmaxf(peak4(a), peak4(b)));
    const float scale = fmaxf(peak / (16.f * 127.f), 1e-30f);
    if (!threadIdx.x) scales[blockIdx.x] = scale;
    q[i] = quantize4(a, 16.f * scale);
    q[i + 32] = quantize4(b, 16.f * scale);
}

__device__ int quartet() {
    return (threadIdx.x / 32) * 64 + threadIdx.x % 32;
}

__global__ void rotate_quantize(int width, const float4* x, char4* q, float* scales) {
    const int i = blockIdx.x * (width / 4) + quartet();
    quantize_group(i, x[i], x[i + 32], q, scales);
}

__device__ float rescale(int sum, float x, float w, float bias) {
    // Fusing the bias into the product can change the next layer's integer codes.
    return __fmul_rn(static_cast<float>(sum), x * w) + bias;
}

__global__ void dequantize(int count, int width, float* y, const float* x_scale, const float* w_scale,
                           const float* bias) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= count) return;
    const int j = i % width;
    // The INT32 accumulator and the FP32 output use the same four bytes per element.
    y[i] = rescale(__float_as_int(y[i]), x_scale[i / width], w_scale[j], bias[j]);
}

__device__ float gelu(int sum, float x, float w, float bias) {
    const float a = rescale(sum, x, w, bias);
    // Preserve the former FP32 store before the first butterfly addition.
    return __fmul_rn(.5f * a, 1.f + tanhf(.7978845608028654f * (a + .044715f * a * a * a)));
}

__global__ void gelu_quantize(int width, const int4* sums, const float* x_scale, const float4* w_scale,
                              const float4* bias, char4* q, float* scales) {
    const int start = blockIdx.x * (width / 4);
    const float x = x_scale[blockIdx.x];
    auto load = [&](int j) {
        const auto s = sums[start + j];
        const auto w = w_scale[j], b = bias[j];
        return float4{gelu(s.x, x, w.x, b.x), gelu(s.y, x, w.y, b.y), gelu(s.z, x, w.z, b.z),
                      gelu(s.w, x, w.w, b.w)};
    };
    const int j = quartet();
    quantize_group(start + j, load(j), load(j + 32), q, scales);
}

void product(cublasHandle_t handle, QuantizedRows x, int outputs, const std::int8_t* weights, float* y) {
    const int one = 1, zero = 0;
    check(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, outputs, x.rows, x.inputs, &one, weights, CUDA_R_8I,
                       x.inputs, x.values, CUDA_R_8I, x.inputs, &zero, y, CUDA_R_32I, outputs,
                       CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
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
                           const float* scale, bool adaptive, bool silu) {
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
        y[j] = silu ? a / (1.f + expf(-a)) : a;
    }
}

__global__ void residual(int count, float* x, const float* delta, const float* gate, int width) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i < count) x[i] += gate ? gate[i % width] * delta[i] : delta[i];
}

} // namespace

std::size_t linear_workspace(int rows, int inputs) {
    return static_cast<std::size_t>(rows) * (inputs + sizeof(float));
}

QuantizedRows convrot_quantize(int rows, int inputs, const float* x, void* scratch) {
    auto* q = static_cast<std::int8_t*>(scratch);
    auto* row_scales = reinterpret_cast<float*>(q + rows * inputs);
    rotate_quantize<<<rows, inputs / 8>>>(inputs, reinterpret_cast<const float4*>(x),
                                          static_cast<char4*>(scratch), row_scales);
    check(cudaGetLastError());
    return {q, row_scales, rows, inputs};
}

void convrot_linear(cublasHandle_t handle, QuantizedRows x, int outputs, const std::int8_t* weights,
                    const float* scales, const float* bias, float* y) {
    product(handle, x, outputs, weights, y);
    dequantize<<<grid(x.rows * outputs), threads>>>(x.rows * outputs, outputs, y, x.scales, scales, bias);
    check(cudaGetLastError());
}

QuantizedRows convrot_gelu(cublasHandle_t handle, QuantizedRows x, int outputs, const std::int8_t* weights,
                           const float* scales, const float* bias, float* sums, void* scratch) {
    product(handle, x, outputs, weights, sums);
    auto* q = static_cast<std::int8_t*>(scratch);
    auto* row_scales = reinterpret_cast<float*>(q + x.rows * outputs);
    gelu_quantize<<<x.rows, outputs / 8>>>(outputs, reinterpret_cast<const int4*>(sums), x.scales,
                                           reinterpret_cast<const float4*>(scales),
                                           reinterpret_cast<const float4*>(bias),
                                           static_cast<char4*>(scratch), row_scales);
    check(cudaGetLastError());
    return {q, row_scales, x.rows, outputs};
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
               const float* scale, bool adaptive, bool silu) {
    // The finest VAE levels have millions of short rows. Only omit whole empty warps;
    // every contributing lane keeps the same inputs and FP32 reduction order.
    const int lanes = width < threads ? (width + 31) / 32 * 32 : threads;
    layer_norm<<<rows, lanes>>>(width, x, y, eps, shift, scale, adaptive, silu);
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

} // namespace pi3d
