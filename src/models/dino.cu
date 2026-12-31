#include "kernels/vision.hpp"
#include "kernels/maximum.cuh"

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace pi3d::vision {
namespace {
constexpr int heads = 16, dim = 64, width = heads * dim;
constexpr int tile = 256, threads = 256;

// Downsampling 1024 -> 840 widens the bilinear tent to radius 1024/840.
// At most three source samples contribute, renormalized at the image edges.
struct Taps {
    int start;
    float w[3];
};

__device__ Taps tent(int pixel) {
    constexpr float scale = 1024.f / 840.f;
    const float center = (pixel + .5f) * scale;
    Taps taps;
    taps.start = min(max(int(center) - 1, 0), 1021);
    float sum = 0.f;
    for (int i = 0; i < 3; ++i) {
        taps.w[i] = fmaxf(0.f, 1.f - fabsf(taps.start + i + .5f - center) / scale);
        sum += taps.w[i];
    }
    for (float& w : taps.w)
        w /= sum;
    return taps;
}

// Each block emits a flattened CHW patch in the order of the OIHW filters.
template <int P>
__global__ void patchify(const float* rgb, float* patches, const float* mean, const float* stddev) {
    const int x = blockIdx.x * P + threadIdx.x % P;
    const int y = blockIdx.y * P + threadIdx.x / P;
    float* dst = patches + (blockIdx.y * gridDim.x + blockIdx.x) * (3 * P * P) + threadIdx.x;
    if constexpr (P == 14) {
        const Taps u = tent(x), v = tent(y);
        for (int c = 0; c < 3; ++c) {
            float value = 0.f;
            for (int j = 0; j < 3; ++j) {
                const float* row = rgb + ((v.start + j) * 1024 + u.start) * 3 + c;
                const float horizontal = u.w[0] * row[0] + u.w[1] * row[3] + u.w[2] * row[6];
                value += v.w[j] * horizontal;
            }
            dst[c * P * P] = (value - mean[c]) / stddev[c];
        }
    } else {
        rgb += (y * gridDim.x * P + x) * 3;
        dst[0] = (rgb[0] - .485f) / .229f;
        dst[P * P] = (rgb[1] - .456f) / .224f;
        dst[2 * P * P] = (rgb[2] - .406f) / .225f;
    }
}

template <int P> Map embed(const Net& net, const Map& image, int side) {
    constexpr int prefix = P == 16 ? 5 : 1;
    const std::string base = P == 16 ? "embeddings." : "encoder.backbone.";
    const std::string proj = base + (P == 16 ? "patch_embeddings" : "patch_embed.proj");
    Map patches(side * side, 3 * P * P), mean, stddev;
    if constexpr (P == 14) {
        mean = net.param("encoder.image_mean", {1, 3, 1, 1});
        stddev = net.param("encoder.image_std", {1, 3, 1, 1});
    }
    patchify<P><<<dim3(side, side), P * P>>>(image.data(), patches.data(), mean.data(), stddev.data());
    check(cudaGetLastError());
    Map tokens(prefix + patches.rows, width);
    auto kernel = net.param(proj + ".weight", {width, 3, P, P});
    auto bias = net.param(proj + ".bias", {width});
    dense(net.handle, patches.rows, patches.channels, width, patches.data(), kernel.data(), bias.data(),
          tokens.data() + prefix * width);
    auto cls = net.param(base + "cls_token", {1, 1, width});
    check(cudaMemcpyAsync(tokens.data(), cls.data(), width * sizeof(float), cudaMemcpyDeviceToDevice));
    if constexpr (P == 16) {
        auto regs = net.param(base + "register_tokens", {1, 4, width});
        check(cudaMemcpyAsync(tokens.data() + width, regs.data(), regs.size() * sizeof(float),
                              cudaMemcpyDeviceToDevice));
    }
    return tokens;
}

__device__ float cubic(float x) {
    x = fabsf(x);
    return x <= 1.f ? (1.25f * x - 2.25f) * x * x + 1.f : ((-.75f * x + 3.75f) * x - 6.f) * x + 3.f;
}

// The learned 37x37 grid is rescaled by (60 + 0.1)/37, not by 60/37.
__global__ void add_position(float* patches, const float* grid) {
    constexpr float scale = float(37.0 / 60.1);
    const int token = blockIdx.y, c = blockIdx.x * threads + threadIdx.x;
    const float x = (token % 60 + .5f) * scale - .5f;
    const float y = (token / 60 + .5f) * scale - .5f;
    const int ix = int(floorf(x)), iy = int(floorf(y));
    float value = 0.f;
    for (int j = -1; j <= 2; ++j) {
        const int row = min(max(iy + j, 0), 36) * 37;
        float horizontal = 0.f;
        for (int i = -1; i <= 2; ++i) {
            const int col = min(max(ix + i, 0), 36);
            horizontal += cubic(x - (ix + i)) * grid[(row + col) * width + c];
        }
        value += cubic(y - (iy + j)) * horizontal;
    }
    patches[token * width + c] += value;
}

// DINOv3 shares the same 16 frequencies between the two image axes and all layers.
__global__ void rope_table(float* table) {
    const int i = threadIdx.x;
    const float coord = (2.f * blockIdx.x + 1.f) / gridDim.x - 1.f;
    const float angle = (2.f * CUDART_PI_F * coord) / powf(100.f, i / 16.f);
    float s, c;
    sincosf(angle, &s, &c);
    table[blockIdx.x * 32 + i] = c;
    table[blockIdx.x * 32 + i + 16] = s;
}

__global__ void rotate_qk(float* q, float* k, const float* table) {
    const int lane = threadIdx.x;
    const int axis = lane < 16 ? blockIdx.y : blockIdx.x;
    const float* phase = table + axis * 32 + lane % 16;
    const float c = phase[0], s = phase[16];
    const int token = 5 + blockIdx.y * gridDim.x + blockIdx.x;
    const int i = token * width + threadIdx.y * dim + lane;
    const float a = q[i], b = q[i + 32], u = k[i], v = k[i + 32];
    q[i] = a * c - b * s;
    q[i + 32] = b * c + a * s;
    k[i] = u * c - v * s;
    k[i + 32] = v * c + u * s;
}

__global__ void softmax(float* scores, int n) {
    using Reduce = cub::BlockReduce<float, threads>;
    __shared__ Reduce::TempStorage storage;
    __shared__ float peak, reciprocal;
    extern __shared__ float row[];
    scores += blockIdx.x * n;
    float high = -CUDART_INF_F;
    for (int i = threadIdx.x; i < n; i += threads) {
        row[i] = scores[i];
        high = fmaxf(high, row[i]);
    }
    const float maximum = Reduce(storage).Reduce(high, Maximum{});
    if (threadIdx.x == 0) peak = maximum;
    __syncthreads();
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += threads) {
        row[i] = expf(row[i] - peak);
        sum += row[i];
    }
    const float total = Reduce(storage).Sum(sum);
    if (threadIdx.x == 0) reciprocal = 1.f / total;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += threads)
        scores[i] = row[i] * reciprocal;
}

// Step between heads by 64, but between tokens by either 1024 or 3*1024.
// Only the query axis is tiled: every row attends to the entire sequence.
void attend(cublasHandle_t handle, const float* q, const float* k, const float* v, int pitch, Map& output,
            Map& scores) {
    const int n = output.rows;
    const float scale = .125f, zero = 0.f, one = 1.f;
    for (int start = 0; start < n; start += tile) {
        const int count = std::min(tile, n - start);
        check(cublasSgemmStridedBatched(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, count, dim, &scale, k, pitch,
                                        dim, q + start * pitch, pitch, dim, &zero, scores.data(), n,
                                        count * n, heads));
        softmax<<<count * heads, threads, n * sizeof(float)>>>(scores.data(), n);
        check(cudaGetLastError());
        check(cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, dim, count, n, &one, v, pitch, dim,
                                        scores.data(), n, count * n, &zero, output.data() + start * width,
                                        width, dim, heads));
    }
}

void pre_norm(const Net& net, const std::string& name, const float* x, Map& out, float eps) {
    auto weight = net.param(name + ".weight", {width});
    auto bias = net.param(name + ".bias", {width});
    normalize(out.rows, width, x, out.data(), eps, bias.data(), weight.data());
}

void skip(const Net& net, const std::string& name, Map& x, const Map& delta) {
    auto gain = net.param(name, {width});
    add(x.rows * width, x.data(), delta.data(), gain.data(), width);
}

Map transform(const Net& net, Map x, const Map& rope) {
    const bool v3 = rope.data() != nullptr;
    const float eps = v3 ? 1e-5f : 1e-6f;
    Map work(x.rows, width), scores(heads * tile, x.rows), fused;
    for (int layer = 0; layer < 24; ++layer) {
        const std::string base = (v3 ? "layer." : "encoder.backbone.blocks.") + std::to_string(layer) + ".";
        pre_norm(net, base + "norm1", x.data(), work, eps);
        if (v3) {
            auto q = net.linear(base + "attention.q_proj", work, width);
            auto k = net.linear(base + "attention.k_proj", work, width, false);
            auto v = net.linear(base + "attention.v_proj", work, width);
            rotate_qk<<<dim3(rope.rows, rope.rows), dim3(32, heads)>>>(q.data(), k.data(), rope.data());
            check(cudaGetLastError());
            attend(net.handle, q.data(), k.data(), v.data(), width, work, scores);
        } else {
            auto qkv = net.linear(base + "attn.qkv", work, 3 * width);
            attend(net.handle, qkv.data(), qkv.data() + width, qkv.data() + 2 * width, 3 * width, work,
                   scores);
        }
        skip(net, base + (v3 ? "layer_scale1.lambda1" : "ls1.gamma"), x,
             net.linear(base + (v3 ? "attention.o_proj" : "attn.proj"), work, width));
        pre_norm(net, base + "norm2", x.data(), work, eps);
        {
            auto hidden = net.linear(base + (v3 ? "mlp.up_proj" : "mlp.fc1"), work, 4 * width);
            activate(hidden, Activation::gelu);
            skip(net, base + (v3 ? "layer_scale2.lambda1" : "ls2.gamma"), x,
                 net.linear(base + (v3 ? "mlp.down_proj" : "mlp.fc2"), hidden, width));
        }
        // Project layers 5, 11, 17 and 23 immediately instead of caching four full sequences.
        if (!v3 && layer % 6 == 5) {
            Map patches(x.rows - 1, width);
            pre_norm(net, "encoder.backbone.norm", x.data() + width, patches, eps);
            auto projected =
                net.conv("encoder.output_projections." + std::to_string(layer / 6), patches, width, 1);
            if (layer == 5)
                fused = std::move(projected);
            else
                add(fused.rows * width, fused.data(), projected.data());
        }
    }
    if (!v3) return fused;
    // Trellis conditions on the full sequence with no learned final affine.
    normalize(x.rows, width, x.data(), x.data(), eps);
    return x;
}
} // namespace

Map dino2(const Net& net, const Map& composite) {
    if (composite.channels != 3 || composite.side() != 1024)
        throw std::invalid_argument("MoGe DINOv2 expects a 1024x1024 RGB composite");
    auto x = embed<14>(net, composite, 60);
    {
        auto pos = net.param("encoder.backbone.pos_embed", {1, 1370, width});
        add(width, x.data(), pos.data());
        add_position<<<dim3(width / threads, 60 * 60), threads>>>(x.data() + width, pos.data() + width);
        check(cudaGetLastError());
    }
    return transform(net, std::move(x), {});
}

Map dino3(const Net& net, const Map& composite) {
    const int size = composite.side();
    if (composite.channels != 3 || (size != 512 && size != 1024))
        throw std::invalid_argument("DINOv3 expects a 512x512 or 1024x1024 RGB composite");
    const int side = size / 16;
    Map rope(side, 32);
    rope_table<<<side, 16>>>(rope.data());
    check(cudaGetLastError());
    return transform(net, embed<16>(net, composite, side), rope);
}
} // namespace pi3d::vision
