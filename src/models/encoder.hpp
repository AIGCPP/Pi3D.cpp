#pragma once

#include "pipeline/structure.hpp"

namespace pi3d {
struct Reconstruction;
// Hold the crop and one vision pass on the host, never the multi-GiB dense NAF field.
class Encoder {
    Weights weights;
    std::vector<float> composite, tokens, small;
    float fov = 0;
    int cached_side = 0;

  public:
    explicit Encoder(const Reconstruction& job);
    Condition condition(const Model& model, std::span<const Cell> cells, int resolution);
};
} // namespace pi3d
