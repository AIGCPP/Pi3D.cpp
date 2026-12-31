#include "cascade.hpp"

#include <algorithm>
#include <cmath>
#include <cuda_fp16.h>
#include <memory>
#include <numbers>
#include <stdexcept>

namespace pi3d {
namespace {
constexpr int channels = 1024;
struct UV {
    float u, v;
};

// The reference casts both the sampling grid and the interpolated values to the map dtype.
template <class T> float rounded(float x) {
    if constexpr (std::is_same_v<T, __half>) return __half2float(__float2half(x));
    return x;
}

template <class T>
void sample_map(const Weights& file, const std::string& name, std::size_t side, std::span<const UV> points,
                float* out) {
    const Tensor& map = file.at(name);
    if (map.dtype != (std::is_same_v<T, float> ? "F32" : "F16") ||
        map.shape != std::vector<std::size_t>{side, side, channels})
        throw std::runtime_error("unexpected shape or dtype for " + name);
    auto data = std::make_unique_for_overwrite<T[]>(side * side * channels);
    file.read(map, data.get(), map.bytes);
    // align_corners=false with border replication, including samples outside the image.
    const auto pixel = [side](float uv) {
        return std::clamp(((rounded<T>(uv) + 1.f) * side - 1.f) * .5f, 0.f, float(side - 1));
    };
    for (auto [u, v] : points) {
        const float x = pixel(u), y = pixel(v);
        const auto x0 = std::size_t(x), y0 = std::size_t(y);
        const auto x1 = std::min(x0 + 1, side - 1), y1 = std::min(y0 + 1, side - 1);
        const float fx = x - x0, fy = y - y0;
        const auto* top = data.get() + y0 * side * channels;
        const auto* bottom = data.get() + y1 * side * channels;
        for (int i = 0; i < channels; ++i) {
            const int a = int(x0) * channels + i, b = int(x1) * channels + i;
            const float t = (1.f - fx) * float(top[a]) + fx * float(top[b]);
            const float s = (1.f - fx) * float(bottom[a]) + fx * float(bottom[b]);
            out[i] = rounded<T>((1.f - fy) * t + fy * s);
        }
        out += 2 * channels;
    }
}
} // namespace

std::vector<float> project(const Weights& features, std::span<const Cell> cells, int resolution) {
    const auto& angle = features.at("fov");
    float fov;
    if (angle.dtype != "F32" || angle.shape != std::vector<std::size_t>{1})
        throw std::runtime_error("expected one horizontal FOV in radians");
    features.read(angle, &fov, sizeof(fov));
    if (!(fov > 0.f && fov < std::numbers::pi_v<float>)) throw std::runtime_error("invalid camera FOV");
    const int grid = resolution / 16;
    const float distance = 0.5f / std::tan(fov * .5f);
    const float focal = (16.f / std::tan(fov * .5f)) * resolution / 32.f;
    const auto center = [grid](int x) { return (float(x) / (grid - 1) * 2.f - 1.f) * .5f; };
    std::vector<UV> points;
    points.reserve(cells.size());
    for (auto [x, y, z] : cells) {
        // For the front view the training-grid rotation cancels the camera rotation.
        const float depth = distance - center(z) + 1e-8f;
        const float px = focal * center(x) / depth + resolution * .5f;
        const float py = -focal * center(y) / depth + resolution * .5f;
        if (!std::isfinite(px) || !std::isfinite(py))
            throw std::runtime_error("invalid projected coordinate");
        points.push_back({(px + .5f) / resolution * 2.f - 1.f, (py + .5f) / resolution * 2.f - 1.f});
    }
    std::vector<float> out(cells.size() * 2 * channels);
    sample_map<float>(features, "patches", grid, points, out.data());
    sample_map<__half>(features, "naf", 512, points, out.data() + channels);
    return out;
}
} // namespace pi3d
