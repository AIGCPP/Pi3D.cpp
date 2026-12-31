#pragma once

#include <array>
#include <compare>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace pi3d {
struct Cell {
    int x, y, z;
    auto operator<=>(const Cell&) const = default;
};

struct Field {
    std::vector<Cell> cells;
    std::vector<float> logits; // Seven raw decoder outputs per cell, empty for a cascade handoff.
};

using Point = std::array<float, 3>;
using Face = std::array<std::uint32_t, 3>;
struct Mesh {
    std::vector<Point> vertices;
    std::vector<Face> faces;
};

Mesh dual_mesh(const Field& field, int resolution, bool pixal);
Mesh solid_surface(const Mesh& grid);
inline constexpr std::size_t default_faces = 180000;
void write_glb(const std::filesystem::path& path, Mesh mesh, std::size_t target = default_faces);
} // namespace pi3d
