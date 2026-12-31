#include "kernels/vision.hpp"

#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>
#include <numbers>
#include <stdexcept>

namespace pi3d::vision {
namespace {
constexpr int threads = 256;
constexpr int samples = 64;
constexpr int widths[] = {1024, 256, 128, 64, 32};

// Pixel centers in units of half the image diagonal. Construct both halves from
// their respective endpoints, as in the encoder's symmetric linspace grid.
struct Axis {
    int side;
    float extent, step;
    explicit Axis(int n)
        : side(n), extent((n - 1) / (n * std::numbers::sqrt2)), step(2.f * extent / (n - 1)) {}
    __host__ __device__ float operator()(int i) const {
        return i < side / 2 ? i * step - extent : extent - (side - 1 - i) * step;
    }
};

__global__ void view_plane(Axis axis, float2* uv) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i < axis.side * axis.side) uv[i] = make_float2(axis(i % axis.side), axis(i / axis.side));
}

// A stride-2, kernel-2 transpose convolution has no overlap. Each GEMM
// result has four adjacent spatial phases per output channel (IOHW weights).
__global__ void unpack(int count, int side, int channels, const float4* phases, const float* bias, float* y) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= count) return;
    const int pixel = i / channels, c = i % channels;
    const int pitch = 2 * side * channels;
    y += 2 * (pixel / side) * pitch + 2 * (pixel % side) * channels + c;
    const float4 v = phases[i];
    const float b = bias[c];
    y[0] = v.x + b;
    y[channels] = v.y + b;
    y[pitch] = v.z + b;
    y[pitch + channels] = v.w + b;
}

Map upsample(const Net& net, const std::string& name, const Map& x, int channels) {
    const auto w = net.param(name + ".weight", {std::size_t(x.channels), std::size_t(channels), 2, 2});
    const auto b = net.param(name + ".bias", {std::size_t(channels)});
    Map phases(x.rows, 4 * channels), out(x.rows * 4, channels);
    const float one = 1.f, zero = 0.f;
    check(cublasSgemm(net.handle, CUBLAS_OP_N, CUBLAS_OP_N, phases.channels, x.rows, x.channels, &one,
                      w.data(), phases.channels, x.data(), x.channels, &zero, phases.data(),
                      phases.channels));
    const int n = x.rows * channels;
    unpack<<<(n + threads - 1) / threads, threads>>>(
        n, x.side(), channels, reinterpret_cast<const float4*>(phases.data()), b.data(), out.data());
    check(cudaGetLastError());
    return out;
}

__global__ void preactivate(int count, const float* x, float* y) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i < count) y[i] = x[i] < 0.f ? 0.f : x[i];
}

void advance(const Net& net, const std::string& stack, int level, int blocks, const Map& input, Map& state) {
    const int channels = widths[level];
    const std::string index = std::to_string(level);
    const std::string project = stack + ".input_blocks." + index;
    if (!level) {
        state = net.conv(project, input, channels, 1);
        return;
    }

    const std::string up = stack + ".resamplers." + std::to_string(level - 1);
    state = level == 4 ? resize(state, input.side()) : upsample(net, up + ".0", state, channels);
    state = net.conv(up + ".1", state, channels, 3, Padding::replicate);
    auto scratch = net.conv(project, input, channels, 1);
    const int count = state.rows * channels;
    add(count, state.data(), scratch.data());
    if (level == 4) return;

    // This ViT-L checkpoint has no normalization in any of its residual blocks.
    for (int i = 0; i < blocks; ++i) {
        const auto layer = stack + ".res_blocks." + index + "." + std::to_string(i) + ".layers.";
        preactivate<<<(count + threads - 1) / threads, threads>>>(count, state.data(), scratch.data());
        check(cudaGetLastError());
        auto delta = net.conv(layer + "2", scratch, channels, 3, Padding::replicate);
        activate(delta, Activation::relu);
        delta = net.conv(layer + "5", delta, channels, 3, Padding::replicate);
        add(count, state.data(), delta.data());
    }
}

// Nearest selects pixels 0, 16, ... on a 1024-square image, not cell centers.
// Use the same indices for head values and the full-resolution UV grid.
__host__ __device__ int sample_pixel(int i, int side) {
    return i * side / samples;
}

// Compose the bilinear head resize and nearest-neighbor 64x64 selection.
__global__ void sample_camera(int side, int image, const float* points, const float* mask, float4* out) {
    const int i = blockIdx.x * threads + threadIdx.x;
    const float scale = float(side) / image;
    const float x = fmaxf(0.f, (sample_pixel(i % samples, image) + .5f) * scale - .5f);
    const float y = fmaxf(0.f, (sample_pixel(i / samples, image) + .5f) * scale - .5f);
    const int left = int(x), right = left + 1 < side ? left + 1 : left;
    const int top = int(y), bottom = top + 1 < side ? top + 1 : top;
    const float dx = x - left, dy = y - top;
    float v[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float* p = c == 3 ? mask : points + c;
        const int stride = c == 3 ? 1 : 3;
        const float a = (1 - dx) * p[(top * side + left) * stride] + dx * p[(top * side + right) * stride];
        const float b =
            (1 - dx) * p[(bottom * side + left) * stride] + dx * p[(bottom * side + right) * stride];
        v[c] = (1 - dy) * a + dy * b;
    }
    const float z = expf(v[2]);
    out[i] = make_float4(z * v[0], z * v[1], z, 1.f / (1.f + expf(-v[3])));
}

struct Ray {
    double x, y, z, u, v;
};

std::vector<Ray> predict(const Net& net, const Map& composite) {
    auto features = dino2(net, composite);
    const int base = features.side();
    Map neck, points, mask;
    // Consume each neck level immediately in both heads instead of retaining the pyramid.
    for (int level = 0; level < 5; ++level) {
        const int side = base << level;
        Map uv(side * side, 2);
        view_plane<<<(uv.rows + threads - 1) / threads, threads>>>(Axis(side),
                                                                   reinterpret_cast<float2*>(uv.data()));
        check(cudaGetLastError());
        if (!level) {
            uv = concat({&features, &uv});
            features = {};
        }
        advance(net, "neck", level, 2, uv, neck);
        advance(net, "points_head", level, 1, neck, points);
        advance(net, "mask_head", level, 1, neck, mask);
    }
    neck = {};
    points = net.conv("points_head.output_blocks.4", points, 3, 1);
    mask = net.conv("mask_head.output_blocks.4", mask, 1, 1);
    Map selected(samples * samples, 4);
    const Axis axis(composite.side());
    sample_camera<<<samples * samples / threads, threads>>>(
        points.side(), axis.side, points.data(), mask.data(), reinterpret_cast<float4*>(selected.data()));
    check(cudaGetLastError());
    const auto data = selected.host();
    std::vector<Ray> rays;
    rays.reserve(selected.rows);
    for (int i = 0; i < selected.rows; ++i) {
        const auto* p = data.data() + 4 * i;
        if (p[3] > .5f)
            rays.push_back({p[0], p[1], p[2], axis(sample_pixel(i % samples, axis.side)),
                            axis(sample_pixel(i / samples, axis.side))});
    }
    return rays;
}

struct Fit {
    double focal, error, gradient, curvature;
};

// Eliminate focal analytically at every shift. Differentiate that optimum too:
// the residual Jacobian is (f'/(z+s) - f/(z+s)^2) * (x,y).
Fit reproject(std::span<const Ray> rays, double shift) {
    double a = 0, b = 0, da = 0, db = 0;
    for (const auto& r : rays) {
        const double w = 1. / (r.z + shift);
        const double cross = (r.x * r.u + r.y * r.v) * w;
        const double norm = (r.x * r.x + r.y * r.y) * w * w;
        a += cross;
        b += norm;
        da -= cross * w;
        db -= 2 * norm * w;
    }
    const double f = a / b, df = (da - f * db) / b;
    Fit fit{f, 0, 0, 0};
    for (const auto& r : rays) {
        const double w = 1. / (r.z + shift), j = (df - f * w) * w;
        const double u = f * w * r.x - r.u, v = f * w * r.y - r.v;
        fit.error += u * u + v * v;
        fit.gradient += j * (r.x * u + r.y * v);
        fit.curvature += j * j * (r.x * r.x + r.y * r.y);
    }
    return fit;
}

float recover_focal(std::span<const Ray> rays) {
    if (rays.size() < 2) return 1.f; // MoGe's underdetermined-mask convention.
    double shift = 0, radius = 100, scale = 0;
    Fit fit = reproject(rays, shift);
    if (!std::isfinite(fit.error)) throw std::runtime_error("non-finite initial MoGe reprojection");
    // In one dimension the LM subproblem is a Gauss-Newton step clipped to
    // the scaled trust interval. Both predicted and actual cost use squared error.
    for (int it = 0; it < 100; ++it) {
        const double norm = std::sqrt(fit.curvature);
        if (std::abs(fit.gradient) <= 1e-8 * norm * std::sqrt(fit.error)) break;
        scale = std::max(scale, norm);
        double step = -fit.gradient / fit.curvature;
        const bool limited = std::abs(step) * scale > 1.1 * radius;
        if (limited) step = std::copysign(radius / scale, step);
        const double length = std::abs(step) * scale;
        if (!it) radius = std::min(radius, length);
        const Fit trial = reproject(rays, shift + step);
        const double linear = fit.gradient * step;
        const double predicted = -2 * linear - fit.curvature * step * step;
        const bool valid = trial.error < 100 * fit.error;
        const double actual = valid ? fit.error - trial.error : -fit.error;
        const double ratio = actual / predicted;
        if (ratio <= .25) {
            const double shrink = actual >= 0 ? .5 : linear / (2 * linear + actual);
            radius = (valid ? std::max(.1, shrink) : .1) * std::min(radius, 10 * length);
        } else if (!limited || ratio >= .75) {
            radius = 2 * length;
        }
        const double tolerance = 1e-3 * fit.error;
        if (ratio >= 1e-4) {
            shift += step;
            fit = trial;
        }
        if ((std::abs(actual) <= tolerance && predicted <= tolerance && ratio <= 2) ||
            radius <= 1e-8 * std::abs(shift) * scale)
            break;
    }
    return float(fit.focal);
}
} // namespace

float moge_fov(const Net& net, const Map& composite) {
    const float focal = recover_focal(predict(net, composite));
    // MoGe substitutes a 60-degree camera only for a failed focal sign/finite check.
    if (!std::isfinite(focal) || focal <= 0) return std::numbers::pi_v<float> / 3;
    const float fx = .5f * focal * std::numbers::sqrt2_v<float>;
    return float(2. * std::atan(.5 / fx));
}
} // namespace pi3d::vision
