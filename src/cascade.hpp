#pragma once

#include "geometry.hpp"
#include "weights.hpp"

#include <span>

namespace pi3d {
struct Reconstruction {
    std::filesystem::path weights, vae, features, output;
    std::filesystem::path stages, models, image, reuse;
    int texture = 2048;
    int resolution = 1024;
    std::uint32_t seed = 42;
    std::size_t faces = default_faces;
    std::size_t budget = 0;
};

std::vector<Cell> refine_cells(std::span<const Cell> cells, bool pixal);
std::vector<float> project(const Weights& features, std::span<const Cell> cells, int resolution);
void reconstruct(const Reconstruction& job);
void export_shape(const Reconstruction& job, bool pixal);
} // namespace pi3d
