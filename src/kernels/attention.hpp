#pragma once

#include <cstddef>
#include <cublas_v2.h>
#include <span>

namespace pi3d {

// Minimum scratch bytes. Long self-attention can use a larger caller-owned span for wider query tiles.
std::size_t attention_workspace(int query_tokens, int context_tokens);

// Q, K lengths are each 1..65536. Self: Q == K, query [Q,3,12,128], key_value null;
// xyz is device [Q,3] in grid coordinates, or null for the dense 16^3 grid.
// Cross: query [Q,12,128], key_value [K,2,12,128], xyz null. Q and K projections
// are modified in place. Both gains are [12,128]; out is [Q,12,128].
void attention(cublasHandle_t handle, float* query, float* key_value, int query_tokens, int context_tokens,
               const int* xyz, const float* gamma_q, const float* gamma_k, float* out,
               std::span<float> scratch);

} // namespace pi3d
