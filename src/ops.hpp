#pragma once

#include <cstddef>
#include <cstdint>
#include <cublas_v2.h>
#include <vector>

namespace pi3d {

void check(cudaError_t status);
void check(cublasStatus_t status);

// Matrices use [rows, channels] storage. The workspace is shared by all linear layers.
std::size_t linear_workspace(int rows, int inputs);
void convrot_linear(cublasHandle_t handle, int rows, int inputs, int outputs, const float* x,
                    const std::int8_t* weights, const float* scales, const float* bias, float* y,
                    void* scratch);
void dense(cublasHandle_t handle, int rows, int inputs, int outputs, const float* x, const float* weights,
           const float* bias, float* y, bool silu = false);
void transpose(cublasHandle_t handle, int rows, int cols, const float* x, float* out);
void normalize(int rows, int width, const float* x, float* y, float eps, const float* shift = nullptr,
               const float* scale = nullptr, bool adaptive = false);
void add(int count, float* x, const float* delta, const float* gate = nullptr, int width = 0);
// Copy a single row to the host only if every row is finite and bit-identical. Scratch holds one device int.
std::vector<float> uniform_row(int rows, int width, const float* x, void* scratch);
void add_bias(int rows, int width, float* x, const float* bias);
void gelu(int count, float* x);

} // namespace pi3d
