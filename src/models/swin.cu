#include "kernels/vision.hpp"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace pi3d::vision {
namespace {
constexpr int width = 192;
constexpr int edge = 12, tokens = edge * edge, offsets = 2 * edge - 1;
constexpr int head_dim = 32;

// Pack non-overlapping RGB patches in the input order of each OIHW filter.
__global__ void patch_rows(const float* rgb, float* patches, int side) {
    const int y = 4 * blockIdx.y + threadIdx.y, x = 4 * blockIdx.x + threadIdx.x;
    const int patch = blockIdx.y * gridDim.x + blockIdx.x;
    const int column = threadIdx.z * 16 + threadIdx.y * 4 + threadIdx.x;
    patches[patch * 48 + column] = y < side && x < side ? rgb[(y * side + x) * 3 + threadIdx.z] : 0.f;
}

Map embed(const Net& net, const Map& image) {
    const int side = image.side(), n = (side + 3) / 4;
    if (side <= 0 || image.channels != 3) throw std::invalid_argument("Swin expects a square RGB map");
    Map patches(n * n, 48), x(n * n, width);
    patch_rows<<<dim3(n, n), dim3(4, 4, 3)>>>(image.data(), patches.data(), side);
    check(cudaGetLastError());
    const auto filters = net.param("bb.patch_embed.proj.weight", {width, 3, 4, 4});
    const auto bias = net.param("bb.patch_embed.proj.bias", {width});
    dense(net.handle, x.rows, patches.channels, width, patches.data(), filters.data(), bias.data(), x.data());
    net.layer_norm("bb.patch_embed.norm", x);
    return x;
}

// The reduction expects the vertical neighbor before the horizontal one.
__global__ void merge_rows(const float* input, float* output, int side, int channels) {
    const int y = 2 * blockIdx.z + blockIdx.x % 2, x = 2 * blockIdx.y + blockIdx.x / 2;
    const int row = (blockIdx.z * gridDim.y + blockIdx.y) * 4 + blockIdx.x;
    for (int c = threadIdx.x; c < channels; c += blockDim.x)
        output[row * channels + c] = y < side && x < side ? input[(y * side + x) * channels + c] : 0.f;
}

Map downsample(const Net& net, const std::string& name, const Map& x) {
    const int side = x.side(), n = (side + 1) / 2;
    Map merged(n * n, 4 * x.channels);
    merge_rows<<<dim3(4, n, n), width>>>(x.data(), merged.data(), side, x.channels);
    check(cudaGetLastError());
    net.layer_norm(name + ".norm", merged);
    return net.linear(name + ".reduction", merged, 2 * x.channels, false);
}

// Both directions use the same permutation. Padding is zero *after* the
// first norm, so those tokens still receive the learned QKV biases.
template <bool pack>
__global__ void window_layout(const float* input, float* output, int side, int channels, int shift) {
    const int padded = gridDim.y * edge;
    int y = blockIdx.z * edge + blockIdx.x / edge + shift;
    int x = blockIdx.y * edge + blockIdx.x % edge + shift;
    if (y >= padded) y -= padded;
    if (x >= padded) x -= padded;
    const int local = ((blockIdx.z * gridDim.y + blockIdx.y) * tokens + blockIdx.x) * channels;
    const int pixel = (y * side + x) * channels;
    const bool valid = y < side && x < side;
    for (int c = threadIdx.x; c < channels; c += blockDim.x) {
        if constexpr (pack)
            output[local + c] = valid ? input[pixel + c] : 0.f;
        else if (valid)
            output[pixel + c] = input[local + c];
    }
}

// One warp owns a query. Only the last window on either axis can contain
// tokens from both sides of a cyclic wrap. Padding itself is not masked.
__global__ void window_softmax(float* scores, const float* bias, int heads, int shift) {
    const int q = blockIdx.x * blockDim.y + threadIdx.y;
    const int window = blockIdx.z * gridDim.y + blockIdx.y;
    float* row = scores + (window * tokens + q) * tokens;
    const int qy = q / edge, qx = q % edge;
    const bool last_y = blockIdx.z + 1 == gridDim.z, last_x = blockIdx.y + 1 == gridDim.y;
    constexpr int items = (tokens + 31) / 32;
    float values[items], peak = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < items; ++i) {
        const int k = i * 32 + threadIdx.x;
        float a = -CUDART_INF_F;
        if (k < tokens) {
            const int ky = k / edge, kx = k % edge;
            const int index = (qy - ky + edge - 1) * offsets + qx - kx + edge - 1;
            a = row[k] + bias[index * heads];
            if ((last_y && (qy < shift) != (ky < shift)) || (last_x && (qx < shift) != (kx < shift)))
                a -= 100.f;
        }
        values[i] = a;
        peak = fmaxf(peak, a);
    }
    for (int step = 16; step; step >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, step));
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < items; ++i) {
        values[i] = expf(values[i] - peak);
        sum += values[i];
    }
    for (int step = 16; step; step >>= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, step);
    const float inv = 1.f / sum;
#pragma unroll
    for (int i = 0; i < items; ++i) {
        const int k = i * 32 + threadIdx.x;
        if (k < tokens) row[k] = values[i] * inv;
    }
}

void attend(const Net& net, const std::string& name, Map& windows, Map& scores, int across, int shift) {
    const int c = windows.channels, heads = c / head_dim, pitch = 3 * c;
    const auto qkv = net.linear(name + ".qkv", windows, pitch);
    const auto bias =
        net.param(name + ".relative_position_bias_table", {offsets * offsets, std::size_t(heads)});
    const float scale = 1.f / std::sqrt(float(head_dim)), one = 1.f, zero = 0.f;
    const int count = across * across, stride = tokens * pitch;
    // Batch windows directly in interleaved QKV storage. Reuse one head's
    // scores and overwrite the packed input with the concatenated result.
    for (int h = 0; h < heads; ++h) {
        const float* q = qkv.data() + h * head_dim;
        check(cublasSgemmStridedBatched(net.handle, CUBLAS_OP_T, CUBLAS_OP_N, tokens, tokens, head_dim,
                                        &scale, q + c, pitch, stride, q, pitch, stride, &zero, scores.data(),
                                        tokens, tokens * tokens, count));
        window_softmax<<<dim3(tokens / 8, across, across), dim3(32, 8)>>>(scores.data(), bias.data() + h,
                                                                          heads, shift);
        check(cudaGetLastError());
        check(cublasSgemmStridedBatched(net.handle, CUBLAS_OP_N, CUBLAS_OP_N, head_dim, tokens, tokens, &one,
                                        q + 2 * c, pitch, stride, scores.data(), tokens, tokens * tokens,
                                        &zero, windows.data() + h * head_dim, c, tokens * c, count));
    }
}

// Normalize into the branch buffer instead of copying the residual for an in-place norm.
void pre_norm(const Net& net, const std::string& name, const Map& x, Map& branch) {
    const auto c = std::size_t(x.channels);
    const auto scale = net.param(name + ".weight", {c});
    const auto bias = net.param(name + ".bias", {c});
    normalize(x.rows, x.channels, x.data(), branch.data(), 1e-5f, bias.data(), scale.data());
}

void stage(const Net& net, const std::string& name, int depth, Map& x) {
    const int side = x.side(), c = x.channels, across = (side + edge - 1) / edge;
    const dim3 grid(tokens, across, across);
    Map branch(x.rows, c), windows(across * across * tokens, c), scores(windows.rows, tokens);
    for (int i = 0; i < depth; ++i) {
        const std::string block = name + ".blocks." + std::to_string(i);
        const int shift = (i % 2) * (edge / 2);
        pre_norm(net, block + ".norm1", x, branch);
        window_layout<true><<<grid, width>>>(branch.data(), windows.data(), side, c, shift);
        check(cudaGetLastError());
        attend(net, block + ".attn", windows, scores, across, shift);
        window_layout<false><<<grid, width>>>(windows.data(), branch.data(), side, c, shift);
        check(cudaGetLastError());
        add(x.rows * c, x.data(), net.linear(block + ".attn.proj", branch, c).data());

        pre_norm(net, block + ".norm2", x, branch);
        auto hidden = net.linear(block + ".mlp.fc1", branch, 4 * c);
        activate(hidden, Activation::gelu);
        add(x.rows * c, x.data(), net.linear(block + ".mlp.fc2", hidden, c).data());
    }
}
} // namespace

Pyramid swin(const Net& net, const Map& normalized) {
    constexpr int depths[] = {2, 2, 18, 2};
    Pyramid features;
    auto x = embed(net, normalized);
    for (int i = 0; i < 4; ++i) {
        const std::string name = "bb.layers." + std::to_string(i);
        stage(net, name, depths[i], x);
        features[i] = std::move(x);
        // The next stage consumes the unnormalized output, not the feature tap.
        if (i < 3) x = downsample(net, name + ".downsample", features[i]);
        net.layer_norm("bb.norm" + std::to_string(i), features[i]);
    }
    return features;
}
} // namespace pi3d::vision
