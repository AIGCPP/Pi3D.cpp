#pragma once

#include "material.hpp"
#include "weights/weights.hpp"

#include <span>

namespace pi3d {
// One byte per parent, low bits in XYZ order. Color and geometry must use identical children.
using Subdivision = std::array<std::vector<std::uint8_t>, 4>;
MaterialField decode_texture(const Weights& vae, std::span<const Cell> cells, std::span<const float> samples,
                             const Subdivision& guide, int resolution, bool pixal, std::size_t budget);
} // namespace pi3d
