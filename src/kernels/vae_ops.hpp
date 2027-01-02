#pragma once

#include "weights/weights.hpp"

#include <cublas_v2.h>
#include <functional>
#include <memory>
#include <span>

namespace pi3d {
// VAE tensors on device are row-major [voxel, channel]. Layers are streamed from BF16 weights.
class VaeOps {
    struct Release {
        VaeOps* owner;
        std::size_t bytes;
        void operator()(void* p) const;
    };

  public:
    template <class T> using Buffer = std::unique_ptr<T, Release>;
    using Features = Buffer<float>;
    VaeOps(const Weights& weights, std::size_t budget);
    ~VaeOps();
    VaeOps(const VaeOps&) = delete;
    VaeOps& operator=(const VaeOps&) = delete;
    std::size_t available() const { return remaining; }
    template <class T> Buffer<T> allocate(std::size_t n) {
        const auto bytes = n * sizeof(T);
        return Buffer<T>(static_cast<T*>(reserve(bytes)), Release{this, bytes});
    }
    // A prefix scan over the eight slots per parent selects [rows, out/8] from a packed convolution.
    struct Selection {
        int rows;
        const int* offsets;
    };
    // Map each child back to its slot. Resolve child neighbors once for reuse or on demand in conv.
    struct Refinement {
        const int* slots;
        const int* offsets;
    };
    Buffer<int> refine_map(int rows, const int* parents, Refinement children);
    static std::size_t patch_rows(int in);
    // A null map selects a dense grid [side,side,side], otherwise map is device [rows,27], -1 for holes.
    // Dense weights: [out,in,3,3,3]; sparse: [out,3,3,3,in]. Input names exclude .weight/.bias.
    Features conv(const std::string& name, const float* x, int rows, int in, int out, int side,
                  const int* map, Selection selected = {}, Refinement children = {});
    // Sparse convolution from host [rows,in]. Emit consecutive nonempty device blocks on the default
    // stream as (first row, row count, data). The callback may modify the block but must not retain it.
    void stream_conv(const std::string& name, const float* host, int rows, int in, int out, const int* map,
                     Selection selected, Refinement children,
                     const std::function<void(int, int, float*)>& emit);
    // Feed the final child convolution from a bounded cache instead of a full child feature table.
    void stream_final(const std::string& name, const float* parents, int rows, int width, int next,
                      const int* map, Refinement children, const std::function<void(int, int, float*)>& emit);
    Features linear(const std::string& name, const float* x, int rows, int in, int out, bool silu = false);
    // Add the ConvNeXt width -> 4*width -> width projection to a separate residual tensor.
    void residual_mlp(const std::string& name, const float* x, float* residual, int rows, int width);
    // Normalize in place. An empty name means no affine parameters.
    void norm(const std::string& name, float* x, int rows, int width, float eps, bool silu = false);

  private:
    [[noreturn]] void budget_exceeded(std::size_t bytes) const;
    void* reserve(std::size_t bytes);
    Features parameter(const std::string& name, const std::vector<std::size_t>& shape);
    Features convolve(const std::string& name, const float* x, int rows, int in, int out, int side,
                      const int* map, Selection selected, Refinement children,
                      const std::function<void(int, int, float*)>& emit,
                      const std::function<void(std::span<const int>, float*)>& read = {});
    const Weights& weights;
    std::unique_ptr<std::uint16_t[]> staging;
    std::size_t staging_capacity = 0;
    std::size_t limit, remaining;
    cublasHandle_t handle{};
};
} // namespace pi3d
