#pragma once

#include "structure.hpp"

namespace pi3d {
// Hold the crop and one vision pass on the host, never the multi-GiB dense NAF field.
class Encoder {
    Weights weights;
    std::vector<float> composite, tokens, small;
    float fov = 0;
    int cached_side = 0;

  public:
    Encoder(const std::filesystem::path& models, const std::filesystem::path& image, bool pixal,
            std::size_t budget, const std::filesystem::path& stages);
    Condition condition(const Model& model, std::span<const Cell> cells, int resolution);
};
} // namespace pi3d
