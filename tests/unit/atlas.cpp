#include "geometry/material.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using namespace pi3d;

void require(bool condition, const char* why) {
    if (!condition) throw std::runtime_error(why);
}

float area(Texcoord a, Texcoord b, Texcoord c) {
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}

void seams() {
    // Shared vertices, sharp folds, and one face xatlas will exclude from its charts.
    const Mesh mesh{{{.25f, .25f, .25f}, {-.25f, -.25f, .25f}, {-.25f, .25f, -.25f}, {.25f, -.25f, -.25f}},
                    {{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 3}, {0, 0, 1}}};
    auto normals = mesh.vertices;
    for (auto& n : normals)
        for (auto& x : n)
            x *= 4 / std::sqrt(3.f);
    const auto atlas = unwrap(mesh, normals, 128);
    const auto count = atlas.mesh.vertices.size();
    require(atlas.mesh.faces.size() == mesh.faces.size(), "unwrap lost a face");
    require(count == atlas.normals.size() && count == atlas.uv.size() && count == atlas.tangents.size(),
            "vertex attribute streams disagree");
    for (std::size_t i = 0; i < mesh.faces.size(); ++i) {
        const auto& f = atlas.mesh.faces[i];
        Texcoord center{};
        for (int j = 0; j < 3; ++j) {
            const auto v = f[j], source = mesh.faces[i][j];
            require(v < count && atlas.mesh.vertices[v] == mesh.vertices[source] &&
                        atlas.normals[v] == normals[source],
                    "unwrap changed a corner or winding");
            for (int k = 0; k < 2; ++k) {
                const auto x = atlas.uv[v][k];
                require(x > 0 && x < 1, "missing outer atlas gutter");
                center[k] += x / 3;
            }
            const auto [x, y, z, w] = atlas.tangents[v];
            const auto& n = normals[source];
            require(std::abs(x * x + y * y + z * z - 1) < 1e-4f && std::abs(w) == 1 &&
                        std::abs(n[0] * x + n[1] * y + n[2] * z) < 1e-4f,
                    "invalid tangent frame");
        }
        for (std::size_t j = 0; j < mesh.faces.size(); ++j) {
            const auto [a, b, c] = atlas.mesh.faces[j];
            const auto u = atlas.uv[a], v = atlas.uv[b], w = atlas.uv[c];
            const auto det = area(u, v, w);
            require(det != 0, "collapsed UV chart");
            const bool inside =
                area(u, v, center) * det > 0 && area(v, w, center) * det > 0 && area(w, u, center) * det > 0;
            require(inside == (i == j), "UV islands overlap");
        }
    }
}

void sparse_texture() {
    constexpr int side = 16;
    Atlas atlas;
    atlas.mesh = {{{-.25f, -.25f, 0}, {.25f, -.25f, 0}, {.25f, .25f, 0}, {-.25f, .25f, 0}},
                  {{0, 1, 2}, {0, 2, 3}}};
    atlas.uv = {{.25f, .25f}, {.75f, .25f}, {.75f, .75f}, {.25f, .75f}};
    atlas.normals.assign(4, {0, 0, 1});
    atlas.tangents.assign(4, {1, 0, 0, 1});
    MaterialField field{
        {{2, 2, 3}, {3, 2, 4}, {2, 3, 4}}, {1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 1, 1}, 8};
    // A second sheet well below the test plane must not contaminate any local sample.
    for (int x = 0; x < 8; ++x)
        for (int y = 0; y < 8; ++y) {
            field.cells.push_back({x, y, 0});
            field.values.insert(field.values.end(), {1, 1, 1, 0, 0, 1});
        }
    const auto maps = bake(atlas, field, atlas.mesh, side);
    auto pixel = [](const auto& image, int x, int y) {
        const int i = 3 * (side * y + x);
        return std::array<int, 3>{image.at(i), image.at(i + 1), image.at(i + 2)};
    };
    // Pixel (5,5) is at grid position (2.25,2.25,3.5): occupied weights 9:3:3.
    require(pixel(maps.base, 5, 5) == std::array{153, 51, 51}, "sparse RGB weights or color space");
    require(pixel(maps.orm, 5, 5) == std::array{255, 204, 102}, "AO, roughness, metallic order");
    const auto right = pixel(maps.base, 6, 5), down = pixel(maps.base, 5, 6);
    require(right[1] > right[2] && down[2] > down[1], "UV origin or axis mismatch");
    require(pixel(maps.base, 11, 5) == std::array{0, 255, 0}, "nearest occupied voxel at 2.3 cells");
    require(pixel(maps.orm, 11, 5) == std::array{255, 0, 255}, "nearest occupied PBR channels");
    const auto normal = pixel(maps.normal, 11, 5);
    require(std::abs(normal[0] - 128) <= 1 && std::abs(normal[1] - 128) <= 1 && normal[2] == 255,
            "flat plane tangent-space normal");
    for (const auto* image : {&maps.base, &maps.orm, &maps.normal})
        require(pixel(*image, 15, 5) == pixel(*image, 11, 5) && pixel(*image, 0, 0) == pixel(*image, 4, 4),
                "missing texture dilation");
}
} // namespace

int main() try {
    seams();
    sparse_texture();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
