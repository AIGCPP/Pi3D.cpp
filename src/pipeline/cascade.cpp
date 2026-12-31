#include "cascade.hpp"

#include "models/decoder.hpp"
#include "models/encoder.hpp"
#include "runtime/runtime.hpp"
#include "structure.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <optional>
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

std::vector<float> noise(std::size_t count, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    std::vector<float> samples(32 * count);
    std::generate(samples.begin(), samples.end(), [&] { return normal(rng); });
    return samples;
}

void condition_snapshot(const fs::path& dir, const std::string& prefix, const Condition& c, const Model& m) {
    const auto n = std::size_t(m.context_tokens);
    write_f32(dir / (prefix + "context.safetensors"), "context", {1, n, feature_width}, c.context);
    if (m.pixal) {
        const auto width = std::size_t(m.projection_width);
        write_f32(dir / (prefix + "projection.safetensors"), "projection",
                  {c.projection.size() / width, width}, c.projection);
    }
}

struct Shape {
    std::vector<Cell> cells;
    std::vector<float> samples;
};

Shape generate(const Reconstruction& job, const Weights& weights, const Weights& vae, Encoder* encoder) {
    const Model structure(weights, Stage::structure);
    const std::string family = structure.pixal ? "pixal" : "trellis";
    std::vector<float> latent;
    if (encoder) {
        auto cond = encoder->condition(structure, {}, 256);
        latent = noise(structure_tokens, job.seed);
        if (!job.stages.empty()) {
            condition_snapshot(job.stages, "structure-", cond, structure);
            write_f32(job.stages / "structure-noise.safetensors", "noise", {1, 32, 16, 16, 16}, latent);
        }
        sample_stage(structure, cond, {}, latent, job.budget);
    } else {
        const Weights input(job.features / (family + ".safetensors"));
        latent = sample_structure(structure, input, 12, job.budget);
    }
    auto cells = decode_structure(vae, latent, job.budget);
    if (!job.stages.empty()) {
        write_f32(job.stages / "structure.safetensors", "latent_tensor", {1, 32, 16, 16, 16}, latent);
        save_grid(job.stages, cells);
    }
    for (int side = 512;; side *= 2) {
        const auto count = cells.size();
        if (!count || count > 65536) throw std::runtime_error("shape requires 1..65536 occupied cells");
        const Model model(weights, side == 512 ? Stage::shape512 : Stage::shape1024);
        const auto prefix = std::to_string(side) + "-";
        std::cerr << "shape " << side << ": " << count << " occupied cells\n";
        auto samples = noise(count, job.seed);
        {
            Condition cond;
            if (encoder)
                cond = encoder->condition(model, cells, side);
            else {
                const Weights features(job.features / (family + "-" + std::to_string(side) + ".safetensors"));
                cond.context = read_context(model, features);
                if (model.pixal) cond.projection = project(features, cells, side);
            }
            if (!job.stages.empty()) {
                std::vector<float> xyz;
                xyz.reserve(count * 3);
                for (auto c : cells)
                    xyz.insert(xyz.end(), {float(c.x), float(c.y), float(c.z)});
                write_f32(job.stages / (prefix + "cells.safetensors"), "cells", {count, 3}, xyz);
                write_f32(job.stages / (prefix + "noise.safetensors"), "noise", {1, 32, count, 1}, samples);
                condition_snapshot(job.stages, prefix, cond, model);
            }
            sample_stage(model, cond, cells, samples, job.budget);
        }
        if (!job.stages.empty())
            write_f32(job.stages / (prefix + "slat.safetensors"), "samples", {1, 32, count, 1}, samples);
        if (side == job.resolution) return {std::move(cells), std::move(samples)};
        auto field = decode_shape(vae, cells, samples, side, true, job.budget);
        cells = refine_cells(field.cells, structure.pixal);
    }
}

Mesh surface(const Reconstruction& job, Field field, bool pixal) {
    Mesh mesh = dual_mesh(field, job.resolution, pixal);
    field = {};
    std::cerr << "dual grid: " << mesh.vertices.size() << " vertices, " << mesh.faces.size()
              << " triangles\n";
    return solid_surface(mesh);
}

Shape restore(const fs::path& dir, int resolution) {
    const auto prefix = std::to_string(resolution) + "-";
    const Weights xyz(dir / (prefix + "cells.safetensors"));
    const Weights shape_file(dir / (prefix + "slat.safetensors"));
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
            if (!(c >= 0.f && c < resolution / 16 && std::trunc(c) == c))
                throw std::runtime_error("invalid saved cell coordinate");
        cells.push_back({int(values[i]), int(values[i + 1]), int(values[i + 2])});
    }
    std::vector<float> samples(count * 32);
    shape_file.read(slat, samples.data(), slat.bytes);
    return {std::move(cells), std::move(samples)};
}
} // namespace

void validate_reuse(const Reconstruction& job) {
    if (!job.reuse.empty()) restore(job.reuse, job.resolution);
}

void export_shape(const Reconstruction& job, bool pixal) {
    if (fs::exists(job.output)) throw std::runtime_error("output already exists: " + job.output.string());
    const auto shape = restore(job.stages, job.resolution);
    auto field =
        decode_shape(Weights(job.vae), shape.cells, shape.samples, job.resolution, false, job.budget);
    write_glb(job.output, surface(job, std::move(field), pixal), job.faces);
}

void reconstruct(const Reconstruction& job, const Weights* resident) {
    validate_job(job, false);
    std::optional<Weights> local;
    const Weights& weights = resident ? *resident : local.emplace(job.weights);
    const Weights vae(job.vae);
    const bool pixal = weights.contains("model.structure_model.blocks.0.cross_attn.proj_linear.weight");
    if (!job.image.empty() && job.pixal != pixal)
        throw std::runtime_error("diffusion weights do not match selected model family");
    if (!job.stages.empty() && !fs::create_directories(job.stages))
        throw std::runtime_error("use a new directory for --stages");
    std::optional<Encoder> encoder;
    if (!job.image.empty()) {
        progress("foreground", 0, 1, 0);
        encoder.emplace(job);
        progress("vision", 0, 1, .02);
    }
    auto shape = job.reuse.empty() ? generate(job, weights, vae, encoder ? &*encoder : nullptr)
                                   : restore(job.reuse, job.resolution);
    progress("decode", 0, 1, .66);
    Subdivision guide;
    auto field = decode_shape(vae, shape.cells, shape.samples, job.resolution, false, job.budget,
                              encoder ? &guide : nullptr);
    auto mesh = surface(job, std::move(field), pixal);
    if (!encoder) {
        write_glb(job.output, std::move(mesh), job.faces);
        return;
    }
    const Model texture(weights, Stage::texture);
    auto samples = noise(shape.cells.size(), job.seed + 1);
    {
        const auto cond = encoder->condition(texture, shape.cells, job.resolution);
        encoder.reset();
        if (!job.stages.empty()) condition_snapshot(job.stages, "texture-", cond, texture);
        sample_stage(texture, cond, shape.cells, samples, job.budget, shape.samples);
    }
    if (!job.stages.empty())
        write_f32(job.stages / "texture-slat.safetensors", "samples", {1, 32, shape.cells.size(), 1},
                  samples);
    progress("texture_decode", 0, 1, .9);
    const Weights decoder(job.texture_vae);
    auto material = decode_texture(decoder, shape.cells, samples, guide, job.resolution, pixal, job.budget);
    write_material(job.output, std::move(mesh), job.faces, material, job.texture, job.preview, pixal);
}
} // namespace pi3d
