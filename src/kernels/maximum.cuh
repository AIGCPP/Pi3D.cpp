#pragma once

#include <cmath>
#include <cuda_runtime.h>

namespace pi3d {
// CUDA 12.8 does not provide cuda::maximum. Use the same operation as the per-thread softmax scan.
struct Maximum {
    __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};
} // namespace pi3d
