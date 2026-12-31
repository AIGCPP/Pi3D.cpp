#pragma once

#include "geometry/geometry.hpp"
#include "weights/weights.hpp"

#include <span>

namespace pi3d {
struct Reconstruction {
    std::filesystem::path weights, vae, features, output;
    std::filesystem::path stages, image, reuse, preview;
    std::filesystem::path vision, foreground, camera, texture_vae;
    bool pixal = false;
    double fill = 1.0 / 1.1;
    int texture = 2048;
    int resolution = 1024;
    std::uint32_t seed = 42;
    std::size_t faces = default_faces;
    std::size_t budget = 0;
};

std::vector<Cell> refine_cells(std::span<const Cell> cells, bool pixal);
std::vector<float> project(const Weights& features, std::span<const Cell> cells, int resolution);
void reconstruct(const Reconstruction& job,const Weights* resident=nullptr);
void export_shape(const Reconstruction& job, bool pixal);
} // namespace pi3d
