#pragma once

#include "geometry/geometry.hpp"
#include "models/model.hpp"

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
struct Condition {
    std::vector<float> context, projection;
};
std::size_t structure_min_bytes(const Model& model);
std::vector<float> read_context(const Model& model, const Weights& features);
std::vector<float> sample_structure(const Model& model, const Weights& features, int steps,
                                    std::size_t budget);
void sample_stage(const Model& model, const Condition& condition, std::span<const Cell> cells,
                  std::span<float> noise, std::size_t budget, std::span<const float> shape = {});
} // namespace pi3d
