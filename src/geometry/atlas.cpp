#include "runtime/runtime.hpp"
#include "shading.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

#include <meshoptimizer.h>
#include <xatlas.h>

namespace pi3d {
namespace {
using Index = std::uint32_t;
constexpr Index empty = UINT32_MAX;
static_assert(sizeof(Face) == 3 * sizeof(Index) && sizeof(Tangent) == 4 * sizeof(float));

void check_side(int side) {
    if (side <= 0 || std::uint64_t(side) * side >= empty) throw std::invalid_argument("invalid atlas size");
}

// Bound xatlas's repeated chart-growth scans on large connected surfaces. Material
// IDs only partition the work; all resulting islands are packed into one texture.
std::vector<Index> chart_groups(const Mesh& mesh) {
    constexpr Index group_size = 1024;
    const auto count = mesh.faces.size();
    if (count <= group_size) return {};
    std::vector<Point> centers(count);
    for (std::size_t i = 0; i < count; ++i)
        for (auto v : mesh.faces[i])
            for (int k = 0; k < 3; ++k)
                centers[i][k] += mesh.vertices[v][k] / 3;
    std::vector<Index> order(count), groups(count);
    meshopt_spatialClusterPoints(order.data(), centers.front().data(), count, sizeof(Point), group_size);
    for (Index i = 0; i < count; ++i)
        groups[order[i]] = i / group_size;
    return groups;
}

void tangents(Atlas& atlas) {
    auto& mesh = atlas.mesh;
    std::vector<Tangent> corners(mesh.faces.size() * 3);
    meshopt_generateTangents(corners.front().data(), mesh.faces.front().data(), corners.size(),
                             mesh.vertices.front().data(), mesh.vertices.size(), sizeof(Point),
                             atlas.normals.front().data(), sizeof(Point), atlas.uv.front().data(),
                             sizeof(Texcoord), meshopt_TangentCompatible | meshopt_TangentZeroFallback);
    atlas.tangents.resize(mesh.vertices.size());
    std::size_t i = 0;
    for (auto& face : mesh.faces) {
        for (auto& v : face) {
            auto t = corners[i++];
            if (t[0] == 0 && t[1] == 0 && t[2] == 0) {
                // An isolated degenerate triangle has no preferred tangent direction.
                const auto [x, y, z] = atlas.normals[v];
                t = std::abs(x) > std::abs(z) ? Tangent{-y, x, 0, t[3]} : Tangent{0, -z, y, t[3]};
                const float length = std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
                for (int k = 0; k < 3; ++k)
                    t[k] /= length;
            }
            if (atlas.tangents[v][3] == 0) {
                atlas.tangents[v] = t;
            } else if (atlas.tangents[v] != t) {
                // A mirrored tangent seam can split an otherwise shared UV vertex.
                mesh.vertices.push_back(mesh.vertices[v]);
                atlas.normals.push_back(atlas.normals[v]);
                atlas.uv.push_back(atlas.uv[v]);
                v = static_cast<Index>(atlas.tangents.size());
                atlas.tangents.push_back(t);
            }
        }
    }
}

void rasterize(const Atlas& atlas, int side, std::span<Texel> samples) {
    for (Index i = 0; i < atlas.mesh.faces.size(); ++i) {
        if ((i & 1023) == 0) checkpoint();
        const auto [a, b, c] = atlas.mesh.faces[i];
        const auto pixel = [&](Index v, int axis) { return double(atlas.uv[v][axis]) * side - .5; };
        const double x0 = pixel(a, 0), x1 = pixel(b, 0), x2 = pixel(c, 0);
        const double y0 = pixel(a, 1), y1 = pixel(b, 1), y2 = pixel(c, 1);
        const double dx1 = x1 - x0, dy1 = y1 - y0, dx2 = x2 - x0, dy2 = y2 - y0;
        const double det = dx1 * dy2 - dx2 * dy1;
        bool covered = false;
        if (det != 0) {
            const double inv = 1 / det;
            const int left = int(std::ceil(std::min({x0, x1, x2}))),
                      right = int(std::floor(std::max({x0, x1, x2})));
            const int top = int(std::ceil(std::min({y0, y1, y2}))),
                      bottom = int(std::floor(std::max({y0, y1, y2})));
            for (int y = top; y <= bottom; ++y) {
                for (int x = left; x <= right; ++x) {
                    const double u = ((x - x0) * dy2 - (y - y0) * dx2) * inv;
                    const double v = ((y - y0) * dx1 - (x - x0) * dy1) * inv;
                    if (u < 0 || v < 0 || u + v > 1) continue;
                    samples[std::size_t(y) * side + x] = {i, float(u), float(v)};
                    covered = true;
                }
            }
        }
        // Keep sub-pixel islands represented without displacing a center sample.
        if (!covered) {
            const int x = std::clamp(int((x0 + x1 + x2) / 3 + .5), 0, side - 1);
            const int y = std::clamp(int((y0 + y1 + y2) / 3 + .5), 0, side - 1);
            auto& t = samples[std::size_t(y) * side + x];
            if (t.face == empty) t = {i, 1.f / 3, 1.f / 3};
        }
    }
}

// One balanced spatial index serves both the trilinear support cube and the
// nearest occupied cell when the solid surface lies outside the decoder shell.
struct Sampler {
    struct Site {
        Point p;
        Index row;
        int axis;
    };
    using Channels = std::array<float, 5>;
    struct Query {
        Point p;
        Channels sum{};
        float weight = 0, distance2 = std::numeric_limits<float>::infinity();
        Index nearest = empty;
    };
    const MaterialField& field;
    std::vector<Site> sites;
    static constexpr std::size_t leaf = 12;

    static void partition(std::span<Site> nodes) {
        if (nodes.size() <= leaf) return;
        auto lo = nodes.front().p, hi = lo;
        for (const auto& s : nodes)
            for (int k = 0; k < 3; ++k) {
                lo[k] = std::min(lo[k], s.p[k]);
                hi[k] = std::max(hi[k], s.p[k]);
            }
        int axis = 0;
        for (int k = 1; k < 3; ++k)
            if (hi[k] - lo[k] > hi[axis] - lo[axis]) axis = k;
        const auto mid = nodes.size() / 2;
        std::nth_element(nodes.begin(), nodes.begin() + mid, nodes.end(),
                         [axis](const Site& a, const Site& b) { return a.p[axis] < b.p[axis]; });
        nodes[mid].axis = axis;
        partition(nodes.first(mid));
        partition(nodes.subspan(mid + 1));
    }

    explicit Sampler(const MaterialField& material) : field(material) {
        const auto count = field.cells.size();
        if (field.resolution <= 0 || !count || count >= empty || field.values.size() != count * 6)
            throw std::invalid_argument("invalid material field dimensions");
        sites.reserve(count);
        for (Index i = 0; i < count; ++i) {
            const auto [x, y, z] = field.cells[i];
            if (std::min({x, y, z}) < 0 || std::max({x, y, z}) >= field.resolution)
                throw std::invalid_argument("material cell outside grid");
            sites.push_back({{float(x), float(y), float(z)}, i, 0});
        }
        for (float v : field.values)
            if (!std::isfinite(v)) throw std::invalid_argument("non-finite material channel");
        partition(sites);
    }

    void visit(const Site& s, Query& q) const {
        const float x = std::abs(s.p[0] - q.p[0]), y = std::abs(s.p[1] - q.p[1]),
                    z = std::abs(s.p[2] - q.p[2]);
        const float d = x * x + y * y + z * z;
        if (d < q.distance2 || (d == q.distance2 && s.row < q.nearest)) {
            q.distance2 = d;
            q.nearest = s.row;
        }
        if (x >= 1 || y >= 1 || z >= 1) return;
        const float w = (1 - x) * (1 - y) * (1 - z);
        q.weight += w;
        for (std::size_t k = 0; k < q.sum.size(); ++k)
            q.sum[k] += w * field.values[std::size_t(s.row) * 6 + k];
    }

    void search(std::span<const Site> nodes, Query& q) const {
        if (nodes.size() <= leaf) {
            for (const auto& s : nodes)
                visit(s, q);
            return;
        }
        const auto mid = nodes.size() / 2;
        const auto& pivot = nodes[mid];
        visit(pivot, q);
        const float split = q.p[pivot.axis] - pivot.p[pivot.axis];
        auto near = nodes.first(mid), far = nodes.subspan(mid + 1);
        if (split > 0) std::swap(near, far);
        search(near, q);
        if (std::abs(split) < 1 || split * split <= q.distance2) search(far, q);
    }

    Channels sample(Point p) const {
        for (auto& x : p)
            x = (x + .5f) * field.resolution - .5f; // integer grid positions are voxel centers
        Query q{p};
        search(sites, q);
        if (q.weight > 1e-8f) {
            for (auto& v : q.sum)
                v /= q.weight;
        } else {
            std::copy_n(field.values.data() + std::size_t(q.nearest) * 6, q.sum.size(), q.sum.data());
        }
        return q.sum;
    }
};

void paint(const Atlas& atlas, const MaterialField& material, std::span<const Texel> samples, Maps& maps) {
    const Sampler sampler(material);
    const auto byte = [](float v) { return static_cast<std::uint8_t>(std::clamp(v, 0.f, 1.f) * 255 + .5f); };
    const auto limit = std::min(16u, 1u + unsigned(maps.side) / 128);
    const auto workers = std::clamp(std::thread::hardware_concurrency(), 1u, limit);
    auto run = [&, control = active](unsigned worker) {
        const auto end = samples.size() * (worker + 1) / workers;
        for (auto i = samples.size() * worker / workers; i < end; ++i) {
            if ((i & 255) == 0 && control.stop && control.stop(control.state)) return;
            const auto [face, b, c] = samples[i];
            if (face == empty) continue;
            const auto [u, v, w] = atlas.mesh.faces[face];
            const auto& points = atlas.mesh.vertices;
            Point p;
            for (int k = 0; k < 3; ++k)
                p[k] = (1 - b - c) * points[u][k] + b * points[v][k] + c * points[w][k];
            const auto attr = sampler.sample(p);
            // The decoder already emits sRGB base color. Roughness and metallic are linear.
            for (int k = 0; k < 3; ++k)
                maps.base[3 * i + k] = byte(attr[k]);
            maps.orm[3 * i + 1] = byte(attr[4]);
            maps.orm[3 * i + 2] = byte(attr[3]);
        }
    };
    std::vector<std::jthread> threads;
    threads.reserve(workers - 1);
    for (unsigned i = 1; i < workers; ++i)
        threads.emplace_back(run, i);
    run(0);
    threads.clear();
    checkpoint();
}

// Exact nearest-coverage dilation in two linear passes. Reuse the completed
// shading samples for vertical source rows, then intersect distance parabolas.
void dilate(std::span<Texel> samples, Maps& maps) {
    const int side = maps.side;
    for (int y = 0; y < side; ++y)
        for (auto i = std::size_t(y) * side; i < std::size_t(y + 1) * side; ++i)
            samples[i].face = samples[i].face != empty ? Index(y) : y ? samples[i - side].face : empty;
    struct Run {
        int x;
        double cost, start;
        std::size_t source;
    };
    std::vector<Run> row;
    row.reserve(side);
    for (int y = side - 1; y >= 0; --y) {
        row.clear();
        const auto base = std::size_t(y) * side;
        for (int x = 0; x < side; ++x) {
            auto& nearest = samples[base + x].face;
            if (y + 1 < side) {
                const auto below = samples[base + side + x].face;
                if (below != empty && (nearest == empty || std::abs(int(below) - y) < y - int(nearest)))
                    nearest = below;
            }
            if (nearest == empty) continue;
            const double dy = double(nearest) - y, cost = double(x) * x + dy * dy;
            double start = 0;
            while (!row.empty()) {
                start = (cost - row.back().cost) / (2 * (x - row.back().x));
                if (start > row.back().start) break;
                row.pop_back();
            }
            row.push_back({x, cost, row.empty() ? 0 : start, std::size_t(nearest) * side + x});
        }
        std::size_t k = 0;
        for (int x = 0; x < side; ++x) {
            while (k + 1 < row.size() && x >= row[k + 1].start)
                ++k;
            if (samples[base + x].face == Index(y)) continue;
            for (auto* image : {&maps.base, &maps.orm, &maps.normal})
                std::copy_n(image->data() + 3 * row[k].source, 3, image->data() + 3 * (base + x));
        }
    }
}
} // namespace

Atlas unwrap(const Mesh& mesh, std::span<const Point> normals, int side) {
    check_side(side);
    if (mesh.vertices.empty() || mesh.vertices.size() >= empty || normals.size() != mesh.vertices.size() ||
        mesh.faces.empty() || mesh.faces.size() > empty / 3)
        throw std::invalid_argument("invalid mesh or normals for UV unwrap");
    for (const auto& f : mesh.faces)
        for (auto v : f)
            if (v >= mesh.vertices.size()) throw std::invalid_argument("mesh index outside vertex array");
    Control control = active;
    std::unique_ptr<xatlas::Atlas, decltype(&xatlas::Destroy)> packed(xatlas::Create(), xatlas::Destroy);
    {
        // xatlas uses an absolute area epsilon. Work in grid-scale units so the
        // small triangles of a normalized object aren't discarded as zero area.
        auto positions = mesh.vertices;
        for (std::size_t i = 0; i < positions.size(); ++i) {
            if (normals[i] == Point{}) throw std::invalid_argument("zero surface normal");
            for (int k = 0; k < 3; ++k) {
                positions[i][k] *= 1024;
                if (!std::isfinite(positions[i][k]) || !std::isfinite(normals[i][k]))
                    throw std::invalid_argument("non-finite mesh attribute");
            }
        }
        const auto groups = chart_groups(mesh);
        xatlas::MeshDecl decl;
        decl.vertexPositionData = positions.data();
        decl.vertexNormalData = normals.data();
        decl.vertexPositionStride = decl.vertexNormalStride = sizeof(Point);
        decl.vertexCount = static_cast<Index>(positions.size());
        decl.indexData = mesh.faces.data();
        decl.indexFormat = xatlas::IndexFormat::UInt32;
        decl.indexCount = static_cast<Index>(mesh.faces.size() * 3);
        decl.faceMaterialData = groups.empty() ? nullptr : groups.data();
        if (control.stop)
            xatlas::SetProgressCallback(
                packed.get(),
                [](xatlas::ProgressCategory, int, void* data) {
                    const auto& c = *static_cast<const Control*>(data);
                    return !c.stop(c.state);
                },
                &control);
        const auto error = xatlas::AddMesh(packed.get(), decl);
        if (error != xatlas::AddMeshError::Success)
            throw std::runtime_error(std::string("UV unwrap: ") + xatlas::StringForEnum(error));
    }
    xatlas::ChartOptions charts;
    charts.maxIterations = 0; // greedy charts, without the quadratic global merge pass
    xatlas::PackOptions pack;
    pack.resolution = pack.maxChartSize = std::clamp(side, 32, 4096);
    pack.padding = std::max(1u, pack.resolution / 512);
    xatlas::Generate(packed.get(), charts, pack);
    checkpoint();
    if (packed->atlasCount > 1 || packed->meshCount != 1 ||
        packed->meshes[0].indexCount != mesh.faces.size() * 3)
        throw std::runtime_error("UV unwrap did not return all triangles in one atlas");

    const auto& out = packed->meshes[0];
    Atlas atlas;
    atlas.mesh.faces.resize(mesh.faces.size());
    atlas.mesh.vertices.reserve(out.vertexCount);
    atlas.uv.reserve(out.vertexCount);
    atlas.normals.reserve(out.vertexCount);
    std::vector<Index> remap(out.vertexCount, empty);
    const Index pitch = 2 * pack.padding + 3, width = std::max(packed->width, pitch), columns = width / pitch;
    Index extra = 0;
    for (std::size_t i = 0; i < mesh.faces.size(); ++i) {
        const auto* indices = out.indexArray + 3 * i;
        Texcoord uv[3];
        for (int j = 0; j < 3; ++j) {
            const auto& v = out.vertexArray[indices[j]];
            if (v.xref != mesh.faces[i][j]) throw std::runtime_error("UV unwrap changed face order");
            uv[j] = {v.uv[0], v.uv[1]};
        }
        const float area =
            (uv[1][0] - uv[0][0]) * (uv[2][1] - uv[0][1]) - (uv[1][1] - uv[0][1]) * (uv[2][0] - uv[0][0]);
        const bool collapsed = !std::isfinite(area) || area == 0;
        if (collapsed) {
            // Give ignored or collapsed faces isolated microcharts below the packed islands.
            const float x = (extra % columns) * pitch + .5f;
            const float y = packed->height + (extra / columns) * pitch + 2 * pack.padding + .5f;
            uv[0] = {x, y};
            uv[1] = {x + 2, y};
            uv[2] = {x, y + 2};
            ++extra;
        }
        for (int j = 0; j < 3; ++j) {
            auto& v = atlas.mesh.faces[i][j];
            v = remap[indices[j]];
            if (!collapsed && v != empty) continue;
            v = static_cast<Index>(atlas.uv.size());
            if (!collapsed) remap[indices[j]] = v;
            atlas.mesh.vertices.push_back(mesh.vertices[mesh.faces[i][j]]);
            atlas.normals.push_back(normals[mesh.faces[i][j]]);
            atlas.uv.push_back(uv[j]);
        }
    }
    const auto height = packed->height + ((extra + columns - 1) / columns) * pitch;
    for (auto& uv : atlas.uv) {
        uv[0] = (uv[0] + pack.padding) / (width + 2 * pack.padding);
        uv[1] = (uv[1] + pack.padding) / (height + 2 * pack.padding);
    }
    packed.reset();
    tangents(atlas);
    return atlas;
}

Maps bake(const Atlas& atlas, const MaterialField& material, const Mesh& high, int side) {
    check_side(side);
    const auto count = atlas.mesh.vertices.size();
    if (!count || atlas.mesh.faces.empty() || atlas.mesh.faces.size() >= empty || atlas.uv.size() != count ||
        atlas.normals.size() != count || atlas.tangents.size() != count)
        throw std::invalid_argument("incomplete texture atlas");
    for (const auto& p : atlas.mesh.vertices)
        for (float v : p)
            if (!std::isfinite(v)) throw std::invalid_argument("non-finite atlas position");
    for (const auto& uv : atlas.uv)
        for (float v : uv)
            if (!(v >= 0 && v <= 1)) throw std::invalid_argument("UV outside texture atlas");
    for (const auto& f : atlas.mesh.faces)
        for (auto v : f)
            if (v >= count) throw std::invalid_argument("atlas index outside vertex array");
    const auto pixels = std::size_t(side) * side;
    std::vector<Texel> samples(pixels, {empty, 0, 0});
    rasterize(atlas, side, samples);
    Maps maps{side, {}, {}, {}};
    maps.base.resize(3 * pixels);
    maps.orm.resize(3 * pixels);
    maps.normal.resize(3 * pixels);
    paint(atlas, material, samples, maps);
    shade(atlas, high, samples, maps);
    dilate(samples, maps);
    return maps;
}
} // namespace pi3d
