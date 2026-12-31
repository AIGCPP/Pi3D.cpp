#pragma once

#include <cstddef>
#include <cstdint>
#include <cublas_v2.h>
#include <vector>

namespace pi3d {

void check(cudaError_t status);
void check(cublasStatus_t status);

// Device view into the caller's workspace. Activation codes and row scales do not depend on the weights.
struct QuantizedRows {
    const std::int8_t* values;
    const float* scales;
    int rows, inputs;
};
std::size_t linear_workspace(int rows, int inputs);
QuantizedRows convrot_quantize(int rows, int inputs, const float* x, void* scratch);
void convrot_linear(cublasHandle_t handle, QuantizedRows x, int outputs, const std::int8_t* weights,
                    const float* scales, const float* bias, float* y);
// As with convrot_quantize, one warp per 256 channels, at most 8192 channels per row.
// The packed expansion must not alias x.scales, which all blocks still read.
QuantizedRows convrot_gelu(cublasHandle_t handle, QuantizedRows x, int outputs, const std::int8_t* weights,
                           const float* scales, const float* bias, float* sums, void* scratch);
void dense(cublasHandle_t handle, int rows, int inputs, int outputs, const float* x, const float* weights,
           const float* bias, float* y, bool silu = false);
void transpose(cublasHandle_t handle, int rows, int cols, const float* x, float* out);
void normalize(int rows, int width, const float* x, float* y, float eps, const float* shift = nullptr,
               const float* scale = nullptr, bool adaptive = false, bool silu = false);
void add(int count, float* x, const float* delta, const float* gate = nullptr, int width = 0);
// Copy a single row to the host only if every row is finite and bit-identical. Scratch holds one device int.
std::vector<float> uniform_row(int rows, int width, const float* x, void* scratch);
void add_bias(int rows, int width, float* x, const float* bias);

} // namespace pi3d
