#include "cascade.hpp"
#include "encoder.hpp"
#include "image.hpp"
#include "vision.hpp"

#include <algorithm>
#include <cmath>
#include <cuda_fp16.h>
#include <iostream>
#include <memory>
#include <numbers>
#include <stdexcept>

namespace pi3d {
namespace {
constexpr int channels = 1024;
using vision::UV;

// The reference casts both the sampling grid and the interpolated values to the map dtype.
template <class T> float rounded(float x) {
    if constexpr (std::is_same_v<T, __half>) return __half2float(__float2half(x));
    return x;
}

template <class T>
void interpolate(const T* data, std::size_t side, std::span<const UV> points, float* out, int stride) {
    // align_corners=false with border replication, including samples outside the image.
    const auto pixel = [side](float uv) {
        return std::clamp(((rounded<T>(uv) + 1.f) * side - 1.f) * .5f, 0.f, float(side - 1));
    };
    for (auto [u, v] : points) {
        const float x = pixel(u), y = pixel(v);
        const auto x0 = std::size_t(x), y0 = std::size_t(y);
        const auto x1 = std::min(x0 + 1, side - 1), y1 = std::min(y0 + 1, side - 1);
        const float fx = x - x0, fy = y - y0;
        const auto* top = data + y0 * side * channels;
        const auto* bottom = data + y1 * side * channels;
        for (int i = 0; i < channels; ++i) {
            const int a = int(x0) * channels + i, b = int(x1) * channels + i;
            const float t = (1.f - fx) * float(top[a]) + fx * float(top[b]);
            const float s = (1.f - fx) * float(bottom[a]) + fx * float(bottom[b]);
            out[i] = rounded<T>((1.f - fy) * t + fy * s);
        }
        out += stride;
    }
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
    interpolate(data.get(), side, points, out, 2 * channels);
}

std::vector<UV> coordinates(std::span<const Cell> cells, int grid, int resolution, float fov) {
    if (!(fov > 0.f && fov < std::numbers::pi_v<float>)) throw std::runtime_error("invalid camera FOV");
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
    return points;
}
} // namespace

std::vector<float> project(const Weights& features, std::span<const Cell> cells, int resolution) {
    const auto& angle = features.at("fov");
    float fov;
    if (angle.dtype != "F32" || angle.shape != std::vector<std::size_t>{1})
        throw std::runtime_error("expected one horizontal FOV in radians");
    features.read(angle, &fov, sizeof(fov));
    const int grid = resolution / 16;
    auto points = coordinates(cells, grid, resolution, fov);
    std::vector<float> out(cells.size() * 2 * channels);
    sample_map<float>(features, "patches", grid, points, out.data());
    sample_map<__half>(features, "naf", 512, points, out.data() + channels);
    return out;
}

Encoder::Encoder(const std::filesystem::path& models, const std::filesystem::path& image, bool pixal,
                 std::size_t budget, const std::filesystem::path& stages)
    : weights(models / "clip_vision/dino_v3_L_naf_fp32.safetensors") {
    vision::set_budget(budget);
    auto raw = load_image(image);
    std::vector<float> logits;
    if (raw.alpha.empty()) {
        std::cerr << "foreground: BiRefNet\n";
        const Weights bg(models / "background_removal/birefnet.safetensors");
        vision::Net net(bg);
        auto pixels = vision::upload(mask_input(raw), 1024 * 1024, 3);
        logits = vision::foreground(net, pixels).host();
    }
    composite = crop_subject(raw, logits);
    if (pixal) {
        const Weights camera(models / "geometry_estimation/moge_2_vitl_normal_fp16.safetensors");
        vision::Net net(camera);
        fov = vision::moge_fov(net, vision::upload(composite, 1024 * 1024, 3));
        std::cerr << "MoGe horizontal FOV: " << fov * 180 / std::numbers::pi << " degrees\n";
    }
    if (!stages.empty()) {
        write_f32(stages / "composite.safetensors", "composite", {1024, 1024, 3}, composite);
        if (pixal) write_f32(stages / "fov.safetensors", "fov", {1}, {&fov, 1});
    }
}

Condition Encoder::condition(const Model& model, std::span<const Cell> cells, int resolution) {
    const bool structure = model.stage == Stage::structure;
    const bool texture = model.stage == Stage::texture;
    const int side = structure || model.stage == Stage::shape512 ? 512 : 1024;
    if (side == 512 && small.empty()) small = lanczos(composite, 1024, 1024, 512);
    const auto& rgb = side == 512 ? small : composite;
    vision::Net net(weights);
    vision::Map pixels, dino;
    if (cached_side != side || (model.pixal && !structure)) pixels = vision::upload(rgb, side * side, 3);
    if (cached_side != side) {
        std::cerr << "DINOv3: " << side << '\n';
        dino = vision::dino3(net, pixels);
        tokens = dino.host();
        cached_side = side;
    }
    const int patches = side / 16;
    if (tokens.size() != std::size_t(5 + patches * patches) * channels)
        throw std::runtime_error("unexpected DINOv3 token count");
    Condition result;
    result.context.assign(tokens.begin(), tokens.begin() + model.context_tokens * channels);
    if (!model.pixal) return result;

    std::vector<Cell> dense;
    if (structure) {
        dense.reserve(structure_tokens);
        for (int i = 0; i < structure_tokens; ++i)
            dense.push_back({i / 256, i / 16 % 16, i % 16});
        cells = dense;
    }
    const auto points = coordinates(cells, structure ? 16 : resolution / 16, side, fov);
    result.projection.resize(cells.size() * model.projection_width);
    interpolate(tokens.data() + 5 * channels, patches, points, result.projection.data(),
                model.projection_width);
    if (!structure) {
        if (!dino.data()) dino = vision::upload(tokens, 5 + patches * patches, channels);
        auto detail = vision::naf(net, pixels, dino, texture ? 1024 : 512, points);
        if (detail.size() != cells.size() * channels) throw std::runtime_error("invalid NAF feature count");
        for (std::size_t i = 0; i < cells.size(); ++i)
            std::copy_n(detail.data() + i * channels, channels,
                        result.projection.data() + (2 * i + 1) * channels);
    }
    return result;
}
} // namespace pi3d
