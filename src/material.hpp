#pragma once

#include "geometry.hpp"

#include <span>

namespace pi3d {
struct MaterialField {
    std::vector<Cell> cells;   // glTF Y-up voxel coordinates
    std::vector<float> values; // [N,6] RGB, metallic, roughness, opacity in [0,1]
    int resolution;
};
using Texcoord = std::array<float, 2>;
using Tangent = std::array<float, 4>;
struct Atlas {
    Mesh mesh;
    std::vector<Point> normals;
    std::vector<Texcoord> uv; // glTF, top-left origin
    std::vector<Tangent> tangents;
};
struct Maps {
    int side;
    std::vector<std::uint8_t> base, orm, normal; // RGB8 row-major, top row first
};
Atlas unwrap(const Mesh& mesh, std::span<const Point> normals, int side);
Maps bake(const Atlas& atlas, const MaterialField& material, const Mesh& high, int side);
void write_textured_glb(const std::filesystem::path& output, const Atlas& atlas, const Maps& maps);
void write_preview(const std::filesystem::path& output, const Atlas& atlas, const Maps& maps, bool pixal);
void write_material(const std::filesystem::path& output, Mesh mesh, std::size_t target,
                    const MaterialField& material, int side, const std::filesystem::path& preview,
                    bool pixal);
} // namespace pi3d
