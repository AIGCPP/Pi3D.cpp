#pragma once

#include "geometry.hpp"
#include "model.hpp"

#include <cstddef>
#include <filesystem>
#include <span>

namespace pi3d {
struct Request {
    std::filesystem::path weights, input, output;
    std::size_t budget = 0;
    int steps = 0;
    float timestep = 1000.f;
};

void inspect(const std::filesystem::path& path);
void run(const Request& request);
std::vector<float> sample_structure(const Model& model, const Weights& features, int steps,
                                    std::size_t budget);
void sample_shape(const Model& model, const Weights& features, std::span<const Cell> cells,
                  std::span<const float> projection, std::span<float> noise, std::size_t budget);
} // namespace pi3d
