#include "material.hpp"
#include "runtime/runtime.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#include <iostream>
#include <meshoptimizer.h>
#include <nlohmann/json.hpp>
#include <png.h>

namespace pi3d {
namespace {
using Index = std::uint32_t;
using Vector = std::array<double, 3>;
constexpr Index none = std::numeric_limits<Index>::max();
constexpr std::size_t max_bytes = 96 * 1024 * 1024;
static_assert(std::endian::native == std::endian::little && sizeof(Face) == 12 && sizeof(Point) == 12);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

Vector difference(const Point& a, const Point& b) {
    return {double(a[0]) - b[0], double(a[1]) - b[1], double(a[2]) - b[2]};
}

Vector area_vector(const Mesh& mesh, const Face& f) {
    const auto& a = mesh.vertices[f[0]];
    const auto u = difference(mesh.vertices[f[1]], a);
    const auto v = difference(mesh.vertices[f[2]], a);
    return {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
}

void compact(Mesh& mesh) {
    for (const auto& p : mesh.vertices)
        for (float x : p)
            if (!std::isfinite(x)) throw std::runtime_error("Non-finite mesh position");

    std::vector<Index> remap(mesh.vertices.size(), none);
    std::erase_if(mesh.faces, [&](const Face& f) {
        for (auto v : f)
            if (v >= mesh.vertices.size()) throw std::runtime_error("Mesh index out of range");
        if (area_vector(mesh, f) == Vector{}) return true;
        for (auto v : f)
            remap[v] = 0;
        return false;
    });
    if (mesh.faces.empty()) throw std::runtime_error("Mesh has no non-degenerate triangles");

    std::size_t used = 0;
    for (std::size_t i = 0; i < remap.size(); ++i) {
        if (remap[i] == none) continue;
        if (i != used) mesh.vertices[used] = mesh.vertices[i];
        remap[i] = used++;
    }
    if (used == mesh.vertices.size()) return;
    mesh.vertices.resize(used);
    for (auto& f : mesh.faces)
        for (auto& v : f)
            v = remap[v];
}

std::vector<Face> adjacency(const Mesh& mesh) {
    // First use the three slots of each face as linked lists keyed by the lower endpoint.
    std::vector<Face> graph(mesh.faces.size());
    std::vector<Index> first(mesh.vertices.size(), none);
    for (Index i = 0; i < mesh.faces.size(); ++i) {
        const auto& f = mesh.faces[i];
        for (Index j = 0; j < 3; ++j) {
            const auto low = std::min(f[j], f[(j + 1) % 3]);
            graph[i][j] = std::exchange(first[low], 3 * i + j);
        }
    }

    struct Edge {
        Index high, corner;
        bool reverse;
    };
    auto slot = [&](Index corner) -> Index& { return graph[corner / 3][corner % 3]; };
    std::vector<Edge> edges;
    for (auto head : first) {
        edges.clear();
        while (head != none) {
            const auto& f = mesh.faces[head / 3];
            const auto a = f[head % 3], b = f[(head + 1) % 3];
            edges.push_back({std::max(a, b), head, a > b});
            head = std::exchange(slot(head), none);
        }
        std::ranges::sort(edges, {}, &Edge::high);
        for (std::size_t i = 0, end; i < edges.size(); i = end) {
            end = i + 1;
            while (end < edges.size() && edges[end].high == edges[i].high)
                ++end;
            if (end - i != 2) continue; // Boundary or non-manifold edge.
            const auto& a = edges[i];
            const auto& b = edges[i + 1];
            // The low bit says whether the neighbor must be flipped relative to this face.
            const Index flip = a.reverse == b.reverse;
            slot(a.corner) = 2 * (b.corner / 3) + flip;
            slot(b.corner) = 2 * (a.corner / 3) + flip;
        }
    }
    return graph;
}

void orient(Mesh& mesh) {
    const auto graph = adjacency(mesh);
    std::vector<std::int8_t> sign(mesh.faces.size());
    std::vector<Index> component;
    for (Index seed = 0; seed < mesh.faces.size(); ++seed) {
        if (sign[seed]) continue;
        component.clear();
        component.push_back(seed);
        sign[seed] = 1;
        // A local origin makes the signed volume translation invariant even for open patches.
        const auto& origin = mesh.vertices[mesh.faces[seed][0]];
        double volume = 0, scale = 0;
        for (std::size_t j = 0; j < component.size(); ++j) {
            const auto i = component[j];
            const auto& f = mesh.faces[i];
            const auto d = difference(mesh.vertices[f[0]], origin);
            const auto n = area_vector(mesh, f);
            for (int k = 0; k < 3; ++k) {
                const double term = sign[i] * d[k] * n[k];
                volume += term;
                scale += std::abs(term);
            }
            for (auto edge : graph[i]) {
                if (edge == none || sign[edge / 2]) continue;
                sign[edge / 2] = edge % 2 ? -sign[i] : sign[i];
                component.push_back(edge / 2);
            }
        }
        // Keep the seed winding if the volume cancels on a flat sheet.
        const bool invert = volume < -1e-12 * scale;
        for (auto i : component)
            if ((sign[i] < 0) != invert) std::swap(mesh.faces[i][1], mesh.faces[i][2]);
    }
}

// A collapse across a thin neck can leave two opposite copies of the same face.
// Cancel pairs, not all copies: a third copy can still bound the surviving solid.
void cancel_pairs(std::vector<Face>& faces) {
    for (auto& f : faces)
        std::rotate(f.begin(), std::min_element(f.begin(), f.end()), f.end());
    const auto key = [](Face f) {
        if (f[1] > f[2]) std::swap(f[1], f[2]);
        return f;
    };
    std::ranges::sort(faces, {}, key);
    std::size_t kept = 0;
    for (std::size_t begin = 0; begin < faces.size();) {
        Face f = key(faces[begin]);
        int balance = 0;
        do {
            balance += faces[begin] == f ? 1 : -1;
            ++begin;
        } while (begin < faces.size() && key(faces[begin]) == f);
        if (balance < 0) std::swap(f[1], f[2]);
        for (int i = 0; i < std::abs(balance); ++i)
            faces[kept++] = f;
    }
    faces.resize(kept);
}

struct Groups {
    std::vector<Index> parent;
    explicit Groups(std::size_t count) : parent(count) { std::iota(parent.begin(), parent.end(), 0); }
    Index root(Index i) {
        while (i != parent[i]) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    }
    void join(Index a, Index b) { parent[root(b)] = root(a); }
};

void repair_collapses(Mesh& mesh) {
    struct Edge {
        Index lo, hi, corner;
    };
    for (;;) {
        cancel_pairs(mesh.faces);
        compact(mesh);
        std::vector<Edge> edges;
        edges.reserve(mesh.faces.size() * 3);
        for (Index i = 0; i < mesh.faces.size(); ++i) {
            const auto& f = mesh.faces[i];
            for (Index j = 0; j < 3; ++j) {
                auto [a, b] = std::minmax(f[j], f[(j + 1) % 3]);
                edges.push_back({a, b, i * 3 + j});
            }
        }
        const auto key = [](const Edge& e) { return std::pair{e.lo, e.hi}; };
        std::ranges::sort(edges, {}, key);
        Groups pinches(mesh.vertices.size()), fans(edges.size());
        bool contracted = false;
        for (std::size_t i = 0, end; i < edges.size(); i = end) {
            end = i + 1;
            while (end < edges.size() && key(edges[i]) == key(edges[end]))
                ++end;
            if (end - i > 2) {
                // Contract the shared edge, not any of the sheets meeting it. Each
                // contraction removes faces; the next pass cancels any new twins.
                pinches.join(edges[i].lo, edges[i].hi);
                contracted = true;
            } else if (end - i == 2) {
                auto corner = [&](const Edge& e, Index v) {
                    const auto c = e.corner;
                    return mesh.faces[c / 3][c % 3] == v ? c : c / 3 * 3 + (c + 1) % 3;
                };
                for (auto v : {edges[i].lo, edges[i].hi})
                    fans.join(corner(edges[i], v), corner(edges[i + 1], v));
            }
        }
        if (contracted) {
            for (auto& f : mesh.faces)
                for (auto& v : f)
                    v = pinches.root(v);
            compact(mesh);
            continue;
        }
        // Distinct fans meeting at a single point must not share a shading normal.
        std::vector<Point> vertices;
        vertices.reserve(mesh.vertices.size());
        std::vector<Index> remap(edges.size(), none);
        for (Index i = 0; i < edges.size(); ++i) {
            auto& v = mesh.faces[i / 3][i % 3];
            auto& id = remap[fans.root(i)];
            if (id == none) {
                id = static_cast<Index>(vertices.size());
                vertices.push_back(mesh.vertices[v]);
            }
            v = id;
        }
        mesh.vertices = std::move(vertices);
        return;
    }
}

std::vector<Point> smooth_normals(const Mesh& mesh) {
    std::vector<Vector> sums(mesh.vertices.size());
    std::vector<Index> incident(mesh.vertices.size());
    for (Index i = 0; i < mesh.faces.size(); ++i) {
        const auto& f = mesh.faces[i];
        const auto n = area_vector(mesh, f);
        for (auto v : f) {
            incident[v] = i;
            for (int k = 0; k < 3; ++k)
                sums[v][k] += n[k];
        }
    }
    std::vector<Point> normals(sums.size());
    for (std::size_t i = 0; i < sums.size(); ++i) {
        auto n = sums[i];
        if (n == Vector{}) n = area_vector(mesh, mesh.faces[incident[i]]);
        const double length = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        for (int k = 0; k < 3; ++k)
            normals[i][k] = static_cast<float>(n[k] / length);
    }
    return normals;
}

nlohmann::json description(const Mesh& mesh, std::size_t points, std::size_t indices) {
    Point low = mesh.vertices.front(), high = low;
    for (const auto& p : mesh.vertices)
        for (int k = 0; k < 3; ++k) {
            low[k] = std::min(low[k], p[k]);
            high[k] = std::max(high[k], p[k]);
        }
    const auto count = mesh.vertices.size();
    nlohmann::json gltf;
    gltf["asset"] = {{"version", "2.0"}, {"generator", "Pi3D.cpp"}};
    gltf["scene"] = 0;
    gltf["scenes"][0]["nodes"] = {0};
    gltf["nodes"][0]["mesh"] = 0;
    gltf["meshes"][0]["primitives"][0] = {
        {"attributes", {{"POSITION", 0}, {"NORMAL", 1}}}, {"indices", 2}, {"material", 0}};
    gltf["materials"][0] = {{"doubleSided", true}, {"pbrMetallicRoughness", {{"metallicFactor", 0}}}};
    gltf["buffers"][0]["byteLength"] = 2 * points + indices;
    gltf["bufferViews"] = {
        {{"buffer", 0}, {"byteLength", points}, {"target", 34962}},
        {{"buffer", 0}, {"byteOffset", points}, {"byteLength", points}, {"target", 34962}},
        {{"buffer", 0}, {"byteOffset", 2 * points}, {"byteLength", indices}, {"target", 34963}}};
    gltf["accessors"] = {
        {{"bufferView", 0},
         {"componentType", 5126},
         {"count", count},
         {"type", "VEC3"},
         {"min", low},
         {"max", high}},
        {{"bufferView", 1}, {"componentType", 5126}, {"count", count}, {"type", "VEC3"}},
        {{"bufferView", 2}, {"componentType", 5125}, {"count", 3 * mesh.faces.size()}, {"type", "SCALAR"}}};
    return gltf;
}

void simplify(Mesh& mesh, std::size_t target) {
    if (!target) throw std::invalid_argument("triangle target must be positive");
    if (mesh.faces.size() > target) {
        // Keep one indexed copy of these multi-million-triangle grids. Normals must be
        // computed after vertex relocation. Stop at 1% relative error rather than erasing thin parts.
        float error = 0;
        const auto count = meshopt_simplifyWithUpdate(
            mesh.faces.front().data(), mesh.faces.size() * 3, mesh.vertices.front().data(),
            mesh.vertices.size(), sizeof(Point), nullptr, 0, nullptr, 0, nullptr, target * 3, .01f,
            meshopt_SimplifyPrune | meshopt_SimplifyPreserveFolds, &error);
        mesh.faces.resize(count / 3);
        repair_collapses(mesh);
        std::cerr << "export: " << mesh.faces.size() << " triangles (target " << target
                  << "), estimated relative error " << error << '\n';
    }
}

std::vector<std::uint8_t> png(const std::vector<std::uint8_t>& rgb, int side) {
    if (side < 1 || side > 4096 || rgb.size() != std::size_t(side) * side * 3)
        throw std::runtime_error("invalid texture dimensions");
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    image.width = image.height = side;
    image.format = PNG_FORMAT_RGB;
    png_alloc_size_t bytes = PNG_IMAGE_PNG_SIZE_MAX(image);
    std::vector<std::uint8_t> out(bytes);
    if (!png_image_write_to_memory(&image, out.data(), &bytes, 0, rgb.data(), 0, nullptr))
        throw std::runtime_error(std::string("PNG encoding failed: ") + image.message);
    out.resize(bytes);
    return out;
}

void save(const std::filesystem::path& path, const Mesh& mesh, std::span<const Point> normals,
          const Atlas* atlas, const Maps* maps) {
    const auto points = mesh.vertices.size() * sizeof(Point);
    const auto indices = mesh.faces.size() * sizeof(Face);
    auto gltf = description(mesh, points, indices);
    std::size_t binary = 2 * points + indices;
    std::vector<std::span<const std::byte>> parts = {std::as_bytes(std::span(mesh.vertices)),
                                                     std::as_bytes(normals),
                                                     std::as_bytes(std::span(mesh.faces))};
    std::array<std::vector<std::uint8_t>, 3> encoded;
    if (atlas) {
        if (atlas->uv.size() != normals.size() || atlas->tangents.size() != normals.size() ||
            mesh.vertices.size() != normals.size())
            throw std::runtime_error("invalid atlas attribute count");
        auto& views = gltf["bufferViews"];
        auto& accessors = gltf["accessors"];
        auto& attrs = gltf["meshes"][0]["primitives"][0]["attributes"];
        auto attribute = [&](const char* name, const char* type, auto& values) {
            const auto bytes = std::as_bytes(std::span(values));
            attrs[name] = accessors.size();
            accessors.push_back({{"bufferView", views.size()},
                                 {"componentType", 5126},
                                 {"count", values.size()},
                                 {"type", type}});
            views.push_back(
                {{"buffer", 0}, {"byteOffset", binary}, {"byteLength", bytes.size()}, {"target", 34962}});
            parts.push_back(bytes);
            binary += bytes.size();
        };
        attribute("TEXCOORD_0", "VEC2", atlas->uv);
        attribute("TANGENT", "VEC4", atlas->tangents);
        const std::array images{&maps->base, &maps->orm, &maps->normal};
        for (std::size_t i = 0; i < images.size(); ++i) {
            auto& data = encoded[i];
            data = png(*images[i], maps->side);
            gltf["images"][i] = {{"bufferView", views.size()}, {"mimeType", "image/png"}};
            gltf["textures"][i] = {{"source", i}};
            views.push_back({{"buffer", 0}, {"byteOffset", binary}, {"byteLength", data.size()}});
            parts.push_back(std::as_bytes(std::span(data)));
            binary += (data.size() + 3) & ~std::size_t(3);
        }
        auto& material = gltf["materials"][0];
        material["pbrMetallicRoughness"] = {{"baseColorTexture", {{"index", 0}}},
                                            {"metallicRoughnessTexture", {{"index", 1}}}};
        material["occlusionTexture"] = {{"index", 1}};
        material["normalTexture"] = {{"index", 2}};
        gltf["buffers"][0]["byteLength"] = binary;
    }
    auto text = gltf.dump();
    text.append((4 - text.size() % 4) % 4, ' ');
    const auto total = 28 + text.size() + binary;
    if (total > max_bytes) throw std::runtime_error("GLB exceeds 96 MiB; reduce --faces or texture size");
    const Index header[] = {0x46546c67, 2, Index(total), Index(text.size()), 0x4e4f534a};
    const Index chunk[] = {Index(binary), 0x004e4942};
    auto* out = std::fopen(path.c_str(), "wbx");
    if (!out) throw std::system_error(errno, std::generic_category(), path.string());
    auto write = [&](const void* data, std::size_t bytes) {
        return std::fwrite(data, 1, bytes, out) == bytes;
    };
    bool ok = write(header, sizeof(header)) && write(text.data(), text.size()) && write(chunk, sizeof(chunk));
    const Index zero = 0;
    for (const auto bytes : parts)
        ok = ok && write(bytes.data(), bytes.size()) && write(&zero, (4 - bytes.size() % 4) % 4);
    if (std::fclose(out) != 0 || !ok) {
        std::filesystem::remove(path);
        throw std::runtime_error("Failed to write " + path.string());
    }
}
} // namespace

void write_glb(const std::filesystem::path& path, Mesh mesh, std::size_t target) {
    compact(mesh);
    orient(mesh);
    simplify(mesh, target);
    save(path, mesh, smooth_normals(mesh), nullptr, nullptr);
}

void write_textured_glb(const std::filesystem::path& output, const Atlas& atlas, const Maps& maps) {
    save(output, atlas.mesh, atlas.normals, &atlas, &maps);
}

void write_material(const std::filesystem::path& output, Mesh mesh, std::size_t target,
                    const MaterialField& material, int side, const std::filesystem::path& preview,
                    bool pixal) {
    compact(mesh);
    orient(mesh);
    Mesh low = mesh;
    simplify(low, target);
    progress("uv", 0, 1, .93);
    std::cerr << "UV: " << low.faces.size() << " triangles, " << side << " px\n";
    const auto atlas = unwrap(low, smooth_normals(low), side);
    low = {};
    progress("bake", 0, 1, .95);
    std::cerr << "baking base color, ORM and normals\n";
    const auto maps = bake(atlas, material, mesh, side);
    if (!preview.empty()) progress("preview", 0, 1, .99);
    checkpoint();
    write_textured_glb(output, atlas, maps);
    if (!preview.empty()) {
        try {
            write_preview(preview, atlas, maps, pixal);
        } catch (...) {
            std::filesystem::remove(output);
            throw;
        }
    }
}
} // namespace pi3d
