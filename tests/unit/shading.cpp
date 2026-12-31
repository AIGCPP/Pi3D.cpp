#include "geometry/shading.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace {
using namespace pi3d;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

// A square with outward direction (1,2,4), or its reverse for an underside.
void panel(Mesh& mesh, float x, float height, bool underside) {
    const auto start = static_cast<std::uint32_t>(mesh.vertices.size());
    auto vertex = [&](float u, float v) { mesh.vertices.push_back({x + u, v, height - .25f * u - .5f * v}); };
    vertex(-.5f, -.5f);
    vertex(.5f, -.5f);
    vertex(.5f, .5f);
    vertex(-.5f, .5f);
    vertex(0, 0);
    for (std::uint32_t i = 0; i < 4; ++i) {
        Face f{start + 4, start + i, start + (i + 1) % 4};
        if (underside) std::swap(f[1], f[2]);
        mesh.faces.push_back(f);
    }
}

void receiver(Atlas& atlas, float x, float z, Tangent tangent) {
    auto& mesh = atlas.mesh;
    const auto start = static_cast<std::uint32_t>(mesh.vertices.size());
    mesh.vertices.push_back({x - .5f, -.5f, z});
    mesh.vertices.push_back({x + .5f, -.5f, z});
    mesh.vertices.push_back({x, .5f, z});
    mesh.faces.push_back({start, start + 1, start + 2});
    atlas.normals.insert(atlas.normals.end(), 3, Point{0, 0, 1});
    atlas.tangents.insert(atlas.tangents.end(), 3, tangent);
}

void shading() {
    Mesh high;
    panel(high, -1, 0, false);
    panel(high, -1, -.025f, true); // Closer to the low chord, but facing away.
    panel(high, -1, .06f, true);   // Overhang blocks the left hemisphere.
    panel(high, 1, 0, false);
    Atlas atlas;
    receiver(atlas, -1, -.04f, {1, 0, 0, 1});
    receiver(atlas, 1, -.04f, {1, 0, 0, -1});
    receiver(atlas, 1, -.35f, {0, 1, 0, -1}); // Outside the projection cage.
    const Texel samples[]{{0, .25f, .5f}, {1, .25f, .5f}, {2, .25f, .5f}, {UINT32_MAX, 0, 0}};
    Maps maps{2, std::vector<std::uint8_t>(12, 23), std::vector<std::uint8_t>(12, 91),
              std::vector<std::uint8_t>(12, 77)};
    shade(atlas, high, samples, maps);

    require(maps.orm[0] < 30, "overhang did not occlude the recessed texel");
    require(maps.orm[3] > 250 && maps.orm[6] > 250, "an exposed surface occluded itself");
    const Point expected[]{{1, 2, 4}, {1, -2, 4}, {2, 1, 4}};
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k) {
            const float actual = maps.normal[3 * i + k] * (2.f / 255) - 1;
            require(std::abs(actual - expected[i][k] / std::sqrt(21.f)) < .005f,
                    "incorrect high normal or glTF tangent frame");
        }
    for (int i = 0; i < 12; ++i) {
        require(maps.base[i] == 23, "changed base color");
        if (i % 3 || i >= 9) require(maps.orm[i] == 91, "changed a material channel or empty texel");
        if (i >= 9) require(maps.normal[i] == 77, "wrote a normal outside a UV island");
    }

    // Coincident panels force overlapping subtrees without changing the first
    // surface or the set of blocked directions. Every ray still counts only once.
    for (int copy = 0; copy < 32; ++copy) {
        panel(high, -1, 0, false);
        panel(high, -1, -.025f, true);
        panel(high, -1, .06f, true);
        panel(high, 1, 0, false);
    }
    Maps deep = maps;
    std::fill_n(deep.orm.begin(), 9, 0);
    std::fill_n(deep.normal.begin(), 9, 0);
    shade(atlas, high, samples, deep);
    for (int i : {0, 3, 6})
        require(deep.orm[i] == maps.orm[i], "overlapping subtrees changed sky visibility");
    require(deep.normal == maps.normal, "deep projection changed the first visible surface");
}
} // namespace

int main() try {
    shading();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
