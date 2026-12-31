#include "decoder.hpp"

#include "kernels/ops.hpp"
#include "kernels/vae_ops.hpp"

#include <algorithm>
#include <array>
#include <cuda_runtime.h>
#include <stdexcept>
#include <utility>

namespace pi3d {
namespace {
// The eight subchannels of each output channel encode dx, dy, dz, with dz varying fastest.
__device__ int child(int row, int side, int k) {
    const int x = 2 * (row / (side * side)) + (k >> 2);
    const int y = 2 * (row / side % side) + ((k >> 1) & 1);
    const int z = 2 * (row % side) + (k & 1);
    return (x * (2 * side) + y) * (2 * side) + z;
}

__global__ void shuffle(int side, const float* packed, float* out) {
    const int row = blockIdx.x, c = threadIdx.x, width = blockDim.x;
    for (int k = 0; k < 8; ++k)
        out[child(row, side, k) * width + c] = packed[(row * width + c) * 8 + k];
}

__global__ void pool(const float* logits, std::int8_t* occupied) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    bool hit = false;
    for (int k = 0; k < 8; ++k) {
        const float v = logits[child(row, 32, k)];
        if (!isfinite(v)) {
            occupied[row] = -1;
            return;
        }
        hit |= v > 0.f;
    }
    occupied[row] = hit;
}
} // namespace

std::vector<Cell> decode_structure(const Weights& vae, std::span<const float> latent, std::size_t budget) {
    constexpr int tokens = 16 * 16 * 16;
    if (latent.size() != 32 * tokens)
        throw std::invalid_argument("expected a [32,16,16,16] structure latent");
    std::array<float, 8 * tokens> input;
    for (int i = 0; i < tokens; ++i)
        for (int c = 0; c < 8; ++c)
            input[i * 8 + c] = latent[c * tokens + i];

    VaeOps ops(vae, budget);
    int side = 16, width = 512;
    auto x = ops.allocate<float>(input.size());
    check(cudaMemcpy(x.get(), input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
    x = ops.conv("struct_dec.input_layer", x.get(), tokens, 8, width, side, nullptr);
    auto residual = [&](const std::string& name) {
        const int rows = side * side * side;
        auto h = ops.allocate<float>(rows * width);
        check(cudaMemcpy(h.get(), x.get(), rows * width * sizeof(float), cudaMemcpyDeviceToDevice));
        ops.norm(name + ".norm1", h.get(), rows, width, 1e-5f, true);
        h = ops.conv(name + ".conv1", h.get(), rows, width, width, side, nullptr);
        ops.norm(name + ".norm2", h.get(), rows, width, 1e-5f, true);
        h = ops.conv(name + ".conv2", h.get(), rows, width, width, side, nullptr);
        add(rows * width, x.get(), h.get());
    };
    auto upsample = [&](const std::string& name, int next) {
        const int rows = side * side * side;
        x = ops.conv(name, x.get(), rows, width, 8 * next, side, nullptr);
        auto expanded = ops.allocate<float>(rows * 8 * next);
        shuffle<<<rows, next>>>(side, x.get(), expanded.get());
        check(cudaGetLastError());
        x = std::move(expanded);
        side *= 2;
        width = next;
    };

    residual("struct_dec.middle_block.0");
    residual("struct_dec.middle_block.1");
    residual("struct_dec.blocks.0");
    residual("struct_dec.blocks.1");
    upsample("struct_dec.blocks.2.conv", 128);
    residual("struct_dec.blocks.3");
    residual("struct_dec.blocks.4");
    upsample("struct_dec.blocks.5.conv", 32);
    residual("struct_dec.blocks.6");
    residual("struct_dec.blocks.7");
    const int rows = side * side * side;
    ops.norm("struct_dec.out_layer.0", x.get(), rows, width, 1e-5f, true);
    x = ops.conv("struct_dec.out_layer.2", x.get(), rows, width, 1, side, nullptr);

    constexpr int count = 32 * 32 * 32;
    auto occupied = ops.allocate<std::int8_t>(count);
    pool<<<count / 256, 256>>>(x.get(), occupied.get());
    check(cudaGetLastError());
    std::array<std::int8_t, count> mask;
    check(cudaMemcpy(mask.data(), occupied.get(), mask.size(), cudaMemcpyDeviceToHost));
    std::vector<Cell> cells;
    cells.reserve(std::count(mask.begin(), mask.end(), 1));
    for (int i = 0; i < count; ++i) {
        if (mask[i] < 0) throw std::runtime_error("non-finite structure decoder output");
        if (mask[i]) cells.push_back({i / (32 * 32), i / 32 % 32, i % 32});
    }
    return cells;
}
} // namespace pi3d
