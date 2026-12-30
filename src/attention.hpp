#pragma once

#include <cstddef>
#include <cublas_v2.h>

namespace pi3d {

std::size_t attention_workspace(int context_tokens);

// Self: query is [4096,3,12,128] and key_value is null. Cross: query is
// [4096,12,128] and key_value is [context_tokens,2,12,128]. Q and K are
// modified in place. Both gains are [12,128]; out is [4096,12,128].
void attention(cublasHandle_t handle, float* query, float* key_value, int context_tokens,
               const float* gamma_q, const float* gamma_k, float* out, void* scratch);

} // namespace pi3d
