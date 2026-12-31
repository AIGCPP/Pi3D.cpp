#pragma once

#include "material.hpp"

namespace pi3d {
struct Texel {
    std::uint32_t face; // UINT32_MAX means outside a UV island
    float b, c;         // barycentric (1-b-c,b,c)
};
// The surface is the pre-decimation solid mesh. Only write ORM.r and tangent-space normals.
void shade(const Atlas& atlas, const Mesh& high, std::span<const Texel> samples, Maps& maps);
} // namespace pi3d
