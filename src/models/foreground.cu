#include "kernels/vision.hpp"

#include <algorithm>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <utility>

namespace pi3d::vision {
namespace {
constexpr int threads = 256;
constexpr int hidden = 64, planes = 256;

int grid(int n) {
    return (n + threads - 1) / threads;
}

__global__ void eval_bn(int count, int channels, float* x, const float* mean, const float* variance,
                        const float* scale, const float* bias, bool relu) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= count) return;
    const int c = i % channels;
    const float v = (x[i] - mean[c]) * rsqrtf(variance[c] + 1e-5f) * scale[c] + bias[c];
    x[i] = relu ? fmaxf(v, 0.f) : v;
}

void batch_norm(const Net& net, const std::string& name, Map& x, bool relu) {
    const auto channels = std::size_t(x.channels);
    auto mean = net.param(name + ".running_mean", {channels});
    auto variance = net.param(name + ".running_var", {channels});
    auto scale = net.param(name + ".weight", {channels});
    auto bias = net.param(name + ".bias", {channels});
    eval_bn<<<grid(x.size()), threads>>>(x.size(), x.channels, x.data(), mean.data(), variance.data(),
                                         scale.data(), bias.data(), relu);
    check(cudaGetLastError());
}

__global__ void spatial_mean(int rows, const float* x, float* mean) {
    __shared__ float partial[threads];
    const int t = threadIdx.x, c = blockIdx.x;
    float sum = 0.f;
    for (int r = t; r < rows; r += threads)
        sum += x[r * hidden + c];
    partial[t] = sum;
    __syncthreads();
    for (int step = threads / 2; step; step >>= 1) {
        if (t < step) partial[t] += partial[t + step];
        __syncthreads();
    }
    if (!t) mean[c] = partial[0] / rows;
}

// Flatten the filter as [output, tap, input] so that each warp can gather contiguous channels.
template <int K> __global__ void pack_filter(const float* weights, float* packed) {
    constexpr int taps = K * K;
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= planes * taps * hidden) return;
    const int out = i / (taps * hidden), tap = i / hidden % taps;
    packed[i] = weights[(out * hidden + i % hidden) * taps + tap];
}

__device__ float pixel(const float* x, int side, int y, int col, int c) {
    return y >= 0 && y < side && col >= 0 && col < side ? x[(y * side + col) * hidden + c] : 0.f;
}

template <int K>
__global__ void deform_columns(int first, int count, int side, const float* x, const float* offsets,
                               const float* mask, float* cols) {
    constexpr int taps = K * K;
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= count) return;
    const int p = first * taps + i / hidden;
    const int row = p / taps, tap = p % taps, c = i % hidden;
    // Offsets are interleaved (dy, dx) per kernel tap, in source pixel units.
    const float y = (row / side + tap / K - K / 2) + offsets[2 * p];
    const float u = (row % side + tap % K - K / 2) + offsets[2 * p + 1];
    const int y0 = __float2int_rd(y), x0 = __float2int_rd(u);
    const float dy = y - y0, dx = u - x0;
    const float top = (1.f - dx) * pixel(x, side, y0, x0, c) + dx * pixel(x, side, y0, x0 + 1, c);
    const float bottom = (1.f - dx) * pixel(x, side, y0 + 1, x0, c) + dx * pixel(x, side, y0 + 1, x0 + 1, c);
    cols[i] = (2.f * mask[p]) * ((1.f - dy) * top + dy * bottom);
}

// Multiply a block of input channels by its slice of an OI matrix, optionally summing projections.
void project(const Net& net, const Map& x, const float* weight, int stride, Map& y, bool accumulate,
             int first = 0) {
    const float alpha = 1.f, beta = accumulate ? 1.f : 0.f;
    const int rows = std::min(x.rows, y.rows - first);
    check(cublasSgemm(net.handle, CUBLAS_OP_T, CUBLAS_OP_N, y.channels, rows, x.channels, &alpha, weight,
                      stride, x.data(), x.channels, &beta, y.data() + first * y.channels, y.channels));
}

template <int K> Map deform(const Net& net, const std::string& name, const Map& x) {
    constexpr int taps = K * K, width = hidden * taps;
    const auto prefix = name + ".atrous_conv.";
    auto offsets = net.conv(prefix + "offset_conv", x, 2 * taps, K);
    auto mask = net.conv(prefix + "modulator_conv", x, taps, K);
    activate(mask, Activation::sigmoid);
    auto filter = net.param(prefix + "regular_conv.weight", {planes, hidden, K, K});
    if constexpr (K != 1) {
        Map packed(planes, width);
        pack_filter<K><<<grid(packed.size()), threads>>>(filter.data(), packed.data());
        check(cudaGetLastError());
        filter = std::move(packed);
    }
    Map out(x.rows, planes);
    // Bound the largest 7x7 sampling workspace to 64 MiB, including at 256x256.
    Map columns(std::min(x.rows, (16 << 20) / width), width);
    const int side = x.side();
    for (int first = 0; first < x.rows; first += columns.rows) {
        const int count = std::min(columns.rows, x.rows - first) * width;
        deform_columns<K><<<grid(count), threads>>>(first, count, side, x.data(), offsets.data(), mask.data(),
                                                    columns.data());
        check(cudaGetLastError());
        project(net, columns, filter.data(), width, out, false, first);
    }
    batch_norm(net, name + ".bn", out, true);
    return out;
}

Map aspp(const Net& net, const std::string& name, const Map& x) {
    constexpr int stride = 5 * planes;
    auto weights = net.param(name + ".conv1.weight", {hidden, stride, 1, 1});
    Map avg(1, hidden);
    spatial_mean<<<hidden, threads>>>(x.rows, x.data(), avg.data());
    check(cudaGetLastError());
    auto global = net.conv(name + ".global_avg_pool.1", avg, planes, 1, Padding::zero, false);
    batch_norm(net, name + ".global_avg_pool.2", global, true);

    // Fold the five slices of the 1x1 projection into a running sum. Only the pooled slice is
    // spatially constant, so project it once before broadcasting instead of building 1280 channels.
    project(net, global, weights.data() + 4 * planes, stride, avg, false);
    auto sum = resize(avg, x.side(), true);
    auto merge = [&](int index, const Map& branch) {
        project(net, branch, weights.data() + index * planes, stride, sum, true);
    };
    merge(0, deform<1>(net, name + ".aspp1", x));
    merge(1, deform<1>(net, name + ".aspp_deforms.0", x));
    merge(2, deform<3>(net, name + ".aspp_deforms.1", x));
    merge(3, deform<7>(net, name + ".aspp_deforms.2", x));
    batch_norm(net, name + ".bn1", sum, true);
    return sum;
}

Map decoder_block(const Net& net, const std::string& name, Map x, int channels) {
    x = net.conv(name + ".conv_in", x, hidden, 3);
    batch_norm(net, name + ".bn_in", x, true);
    x = aspp(net, name + ".dec_att", x);
    x = net.conv(name + ".conv_out", x, channels, 3);
    batch_norm(net, name + ".bn_out", x, false);
    return x;
}

Pyramid encode(const Net& net, const Map& image) {
    auto full = swin(net, image);
    auto half = swin(net, resize(image, image.side() / 2, true));
    for (std::size_t i = 0; i < full.size(); ++i) {
        auto up = resize(half[i], full[i].side(), true);
        half[i] = {};
        full[i] = concat({&full[i], &up});
    }
    const int side = full[3].side();
    auto a = resize(full[0], side, true);
    auto b = resize(full[1], side, true);
    auto c = resize(full[2], side, true);
    full[3] = decoder_block(net, "squeeze_module.0", concat({&a, &b, &c, &full[3]}), 3072);
    return full;
}

// Each output channel triplet comes from a whole image tile. The tile column is the outer index.
__global__ void fold_tiles(int count, int side, int tiles, const float* rgb, float* folded) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= count) return;
    const int patch = (i / 3) % (tiles * tiles), row = (i / 3) / (tiles * tiles);
    const int y = patch % tiles * side + row / side;
    const int x = patch / tiles * side + row % side;
    folded[i] = rgb[(y * side * tiles + x) * 3 + i % 3];
}

Map patch_features(const Net& net, const Map& image, int level, int side) {
    constexpr int channels[] = {48, 96, 192, 384, 384};
    const auto name = "decoder.ipt_blk" + std::to_string(level);
    const int tiles = image.side() / side;
    Map folded;
    if (tiles > 1) {
        folded = Map(side * side, 3 * tiles * tiles);
        fold_tiles<<<grid(folded.size()), threads>>>(folded.size(), side, tiles, image.data(), folded.data());
        check(cudaGetLastError());
    }
    auto x = net.conv(name + ".conv1", tiles > 1 ? folded : image, hidden, 3);
    return net.conv(name + ".conv_out", x, channels[level - 1], 3);
}

__global__ void apply_gate(int count, int channels, float* x, const float* gate) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i < count) x[i] *= gate[i / channels];
}

void attention(const Net& net, const std::string& level, Map& x) {
    const auto name = "decoder.gdt_convs_" + level;
    auto g = net.conv(name + ".0", x, 16, 3);
    batch_norm(net, name + ".1", g, true);
    auto mask = net.conv("decoder.gdt_convs_attn_" + level + ".0", g, 1, 1);
    activate(mask, Activation::sigmoid);
    apply_gate<<<grid(x.size()), threads>>>(x.size(), x.channels, x.data(), mask.data());
    check(cudaGetLastError());
}
} // namespace

Map foreground(const Net& net, const Map& normalized) {
    if (normalized.rows != 1024 * 1024 || normalized.channels != 3)
        throw std::invalid_argument("BiRefNet expects normalized 1024x1024 RGB");
    auto features = encode(net, normalized);
    auto x = std::move(features[3]);
    for (int level = 4; level >= 1; --level) {
        const auto id = std::to_string(level);
        const int outputs = x.channels / 2;
        {
            auto detail = patch_features(net, normalized, level + 1, x.side());
            x = concat({&x, &detail});
        }
        x = decoder_block(net, "decoder.decoder_block" + id, std::move(x), outputs);
        if (level == 1) break;
        attention(net, id, x);
        auto& skip = features[level - 2];
        auto lateral = net.conv("decoder.lateral_block" + id + ".conv", skip, outputs, 1);
        skip = {};
        x = resize(x, lateral.side(), true);
        add(x.size(), x.data(), lateral.data());
    }

    // The final pointwise readout commutes with bilinear interpolation. Upsample one logit instead
    // of 192 channels, then accumulate the full-resolution RGB branch without concatenating them.
    auto weight = net.param("decoder.conv_out1.0.weight", {1, 240, 1, 1});
    auto bias = net.param("decoder.conv_out1.0.bias", {1});
    Map coarse(x.rows, 1);
    dense(net.handle, x.rows, x.channels, 1, x.data(), weight.data(), bias.data(), coarse.data());
    auto logits = resize(coarse, normalized.side(), true);
    auto detail = patch_features(net, normalized, 1, normalized.side());
    project(net, detail, weight.data() + x.channels, 240, logits, true);
    return logits;
}
} // namespace pi3d::vision
