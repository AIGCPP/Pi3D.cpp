#include "cascade.hpp"

#include "decoder.hpp"
#include "structure.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>

namespace pi3d {
namespace fs = std::filesystem;

std::vector<Cell> refine_cells(std::span<const Cell> cells, bool pixal) {
    // Collapse directly into the 64³ grid. The two models use different half-cell conventions.
    std::vector<bool> occupied(64 * 64 * 64);
    const auto bin = [pixal](int c) {
        if (c < 0 || c >= 512) throw std::runtime_error("invalid subdivision coordinate");
        return pixal ? int(std::nearbyint((c + .5f) * (63.f / 512.f))) : c / 8;
    };
    for (auto c : cells)
        occupied[(bin(c.x) * 64 + bin(c.y)) * 64 + bin(c.z)] = true;
    std::vector<Cell> out;
    for (int i = 0; i < 64 * 64 * 64; ++i)
        if (occupied[i]) out.push_back({i / 4096, (i / 64) % 64, i % 64});
    return out;
}

namespace {
void save_grid(const fs::path& stages, std::span<const Cell> cells) {
    std::vector<float> occupancy(32 * 32 * 32);
    for (auto c : cells)
        occupancy[(c.x * 32 + c.y) * 32 + c.z] = 1.f;
    write_f32(stages / "occupancy.safetensors", "occupancy", {32, 32, 32}, occupancy);
}

Field shape(const Reconstruction& job, const Weights& weights, const Weights& vae, const std::string& family,
            int side, std::span<const Cell> cells) {
    const auto count = cells.size();
    if (!count || count > 65536) throw std::runtime_error("shape requires 1..65536 occupied cells");
    const Model model(weights, side == 512 ? Stage::shape512 : Stage::shape1024);
    const Weights features(job.features / (family + "-" + std::to_string(side) + ".safetensors"));
    std::cerr << "shape " << side << ": " << count << " occupied cells\n";
    std::mt19937 rng(job.seed);
    std::normal_distribution<float> normal;
    std::vector<float> samples(32 * count);
    std::generate(samples.begin(), samples.end(), [&] { return normal(rng); });
    const auto prefix = std::to_string(side) + "-";
    {
        auto projection = model.pixal ? project(features, cells, side) : std::vector<float>{};
        if (!job.stages.empty()) {
            std::vector<float> xyz;
            xyz.reserve(count * 3);
            for (auto c : cells)
                xyz.insert(xyz.end(), {float(c.x), float(c.y), float(c.z)});
            write_f32(job.stages / (prefix + "cells.safetensors"), "cells", {count, 3}, xyz);
            write_f32(job.stages / (prefix + "noise.safetensors"), "noise", {1, 32, count, 1}, samples);
            if (model.pixal)
                write_f32(job.stages / (prefix + "projection.safetensors"), "projection", {count, 2048},
                          projection);
        }
        sample_shape(model, features, cells, projection, samples, job.budget);
    }
    if (!job.stages.empty())
        write_f32(job.stages / (prefix + "slat.safetensors"), "samples", {1, 32, count, 1}, samples);
    return decode_shape(vae, cells, samples, side, side < job.resolution, job.budget);
}
} // namespace

static void finish(const Reconstruction& job, Field field, bool pixal) {
    Mesh mesh = dual_mesh(field, job.resolution, pixal);
    field = {};
    std::cerr << "dual grid: " << mesh.vertices.size() << " vertices, " << mesh.faces.size()
              << " triangles\n";
    mesh = solid_surface(mesh);
    write_glb(job.output, std::move(mesh), job.faces);
}

// Re-export saved shape latents without rerunning either flow network.
void export_shape(const Reconstruction& job, bool pixal) {
    if (fs::exists(job.output)) throw std::runtime_error("output already exists: " + job.output.string());
    const auto prefix = std::to_string(job.resolution) + "-";
    const Weights xyz(job.stages / (prefix + "cells.safetensors"));
    const Weights shape_file(job.stages / (prefix + "slat.safetensors"));
    const Tensor& coords = xyz.at("cells");
    if (coords.dtype != "F32" || coords.shape.size() != 2 || coords.shape[1] != 3 || !coords.shape[0] ||
        coords.shape[0] > 65536)
        throw std::runtime_error("invalid saved cell dimensions");
    const auto count = coords.shape[0];
    const auto& slat = shape_file.at("samples");
    if (slat.dtype != "F32" || slat.shape != std::vector<std::size_t>{1, 32, count, 1})
        throw std::runtime_error("shape latent does not match saved cells");
    std::vector<float> values(count * 3);
    xyz.read(coords, values.data(), coords.bytes);
    std::vector<Cell> cells;
    cells.reserve(count);
    for (std::size_t i = 0; i < values.size(); i += 3) {
        for (auto c : std::span(values).subspan(i, 3))
            if (!(c >= 0.f && c < job.resolution / 16 && std::trunc(c) == c))
                throw std::runtime_error("invalid saved cell coordinate");
        cells.push_back({int(values[i]), int(values[i + 1]), int(values[i + 2])});
    }
    std::vector<float> samples(count * 32);
    shape_file.read(slat, samples.data(), slat.bytes);
    const Weights vae(job.vae);
    finish(job, decode_shape(vae, cells, samples, job.resolution, false, job.budget), pixal);
}

void reconstruct(const Reconstruction& job) {
    if (fs::exists(job.output)) throw std::runtime_error("output already exists: " + job.output.string());
    const Weights weights(job.weights), vae(job.vae);
    const Model structure(weights, Stage::structure);
    const std::string family = structure.pixal ? "pixal" : "trellis";
    const Weights input(job.features / (family + ".safetensors"));
    if (!job.stages.empty() && !fs::create_directories(job.stages))
        throw std::runtime_error("use a new directory for --stages");
    const auto latent = sample_structure(structure, input, 12, job.budget);
    auto cells = decode_structure(vae, latent, job.budget);
    if (!job.stages.empty()) {
        write_f32(job.stages / "structure.safetensors", "latent_tensor", {1, 32, 16, 16, 16}, latent);
        save_grid(job.stages, cells);
    }
    Field field = shape(job, weights, vae, family, 512, cells);
    if (job.resolution == 1024) {
        cells = refine_cells(field.cells, structure.pixal);
        field = {};
        field = shape(job, weights, vae, family, 1024, cells);
    }
    finish(job, std::move(field), structure.pixal);
}
} // namespace pi3d
