#pragma once

#include "geometry/geometry.hpp"
#include "geometry/subdivision.hpp"
#include "weights/weights.hpp"

#include <span>

namespace pi3d {
// The structure latent is [32,16,16,16]. Only the first eight channels are modeled.
std::vector<Cell> decode_structure(const Weights& vae, std::span<const float> latent, std::size_t budget);

// Normalized SLAT samples are channel-major [32,N]. Stop at the last subdivision for the 512 -> 1024 handoff.
// A requested guide records the active children in decoder order for texture decoding on the same cells.
Field decode_shape(const Weights& vae, std::span<const Cell> cells, std::span<const float> samples,
                   int resolution, bool coordinates_only, std::size_t budget, Subdivision* guide = nullptr);
} // namespace pi3d
