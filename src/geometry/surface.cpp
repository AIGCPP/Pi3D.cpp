#include "geometry.hpp"
#include "runtime/runtime.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <deque>
#include <span>
#include <stdexcept>
#include <thread>

namespace pi3d {
namespace {
// A dual grid can have cracks and unoriented, intersecting sheets. Sample a narrow
// unsigned band, then mark the exterior without relying on any triangle winding.
constexpr int resolution = 384;
constexpr float radius = .8f, band = 1.75f;

Point operator-(Point a, Point b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
Point operator*(Point a, float s) {
    return {a[0] * s, a[1] * s, a[2] * s};
}
float dot(Point a, Point b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
Point cross(Point a, Point b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

struct Triangle {
    Point a, b, c;
    Point ab = b - a, bc = c - b, ca = a - c, normal = cross(ab, c - a);
    Point na = cross(normal, ab), nb = cross(normal, bc), nc = cross(normal, ca);
    float length2 = dot(normal, normal);

    static float segment(Point p, Point edge) {
        const auto d = p - edge * std::clamp(dot(p, edge) / dot(edge, edge), 0.f, 1.f);
        return dot(d, d);
    }
    float distance2(Point p) const {
        const auto u = p - a, v = p - b, w = p - c;
        if (dot(u, na) >= 0 && dot(v, nb) >= 0 && dot(w, nc) >= 0) {
            const auto d = dot(u, normal);
            return d * d / length2;
        }
        return std::min({segment(u, ab), segment(v, bc), segment(w, ca)});
    }
};

struct Volume {
    Point origin;
    float step;
    int nx, ny, nz, plane;
    std::vector<float> field;

    explicit Volume(const Mesh& mesh) {
        auto low = mesh.vertices.front(), high = low;
        for (const auto& p : mesh.vertices)
            for (int i = 0; i < 3; ++i) {
                low[i] = std::min(low[i], p[i]);
                high[i] = std::max(high[i], p[i]);
            }
        const auto extent = high - low;
        step = std::max({extent[0], extent[1], extent[2]}) / resolution;
        if (!(step > 0)) throw std::runtime_error("empty dual grid extent");
        for (int i = 0; i < 3; ++i)
            origin[i] = low[i] - 4 * step;
        nx = 9 + int(std::ceil(extent[0] / step));
        ny = 9 + int(std::ceil(extent[1] / step));
        nz = 9 + int(std::ceil(extent[2] / step));
        plane = nx * ny;
        field.assign(plane * nz, band * band);
    }

    void rasterize(Point a, Point b, Point c, int first, int last) {
        Triangle tri{(a - origin) * (1 / step), (b - origin) * (1 / step), (c - origin) * (1 / step)};
        if (tri.length2 <= 1e-20f) return;
        int lo[3], hi[3];
        for (int i = 0; i < 3; ++i) {
            lo[i] = int(std::ceil(std::min({tri.a[i], tri.b[i], tri.c[i]}) - band));
            hi[i] = int(std::floor(std::max({tri.a[i], tri.b[i], tri.c[i]}) + band));
        }
        for (int z = std::max(first, lo[2]); z <= std::min(last, hi[2]); ++z)
            for (int y = lo[1]; y <= hi[1]; ++y)
                for (int x = lo[0]; x <= hi[0]; ++x) {
                    auto& d = field[z * plane + y * nx + x];
                    d = std::min(d, tri.distance2({float(x), float(y), float(z)}));
                }
    }

    void rasterize(const Mesh& grid) {
        // Dual faces arrive in spatial runs. One Z interval per run avoids storing
        // a separate face index for every slab touched by a wide triangle.
        constexpr std::size_t batch = 32;
        const auto faces = [&](std::size_t i) {
            const auto start = i * batch;
            return std::span(grid.faces).subspan(start, std::min(batch, grid.faces.size() - start));
        };
        struct Range {
            int first, last;
        };
        std::vector<Range> ranges((grid.faces.size() + batch - 1) / batch);
        const auto z = [&](float p) { return (p - origin[2]) * (1 / step); };
        for (std::size_t i = 0; i < ranges.size(); ++i) {
            if ((i & 511) == 0) checkpoint();
            const auto run = faces(i);
            float lo = grid.vertices[run.front()[0]][2], hi = lo;
            for (const auto& f : run)
                for (auto k : f) {
                    lo = std::min(lo, grid.vertices[k][2]);
                    hi = std::max(hi, grid.vertices[k][2]);
                }
            ranges[i] = {int(std::ceil(z(lo) - band)), int(std::floor(z(hi) + band))};
        }

        // A worker owns complete planes and visits faces in input order. No
        // shared minima or changes to the floating-point distance calculation.
        constexpr int depth = 8;
        std::atomic<int> next{0};
        auto work = [&, control = active] {
            for (;;) {
                const int first = next.fetch_add(depth, std::memory_order_relaxed);
                if (first >= nz) return;
                const int last = first + depth - 1;
                for (std::size_t i = 0; i < ranges.size(); ++i) {
                    if ((i & 511) == 0 && control.stop && control.stop(control.state)) return;
                    if (ranges[i].first > last || ranges[i].last < first) continue;
                    for (const auto& f : faces(i))
                        rasterize(grid.vertices[f[0]], grid.vertices[f[1]], grid.vertices[f[2]], first, last);
                }
            }
        };
        const auto slabs = static_cast<unsigned>((nz + depth - 1) / depth);
        const auto count = std::min({16u, std::thread::hardware_concurrency(), slabs});
        std::vector<std::jthread> pool;
        for (unsigned i = 1; i < count; ++i)
            pool.emplace_back(work);
        work();
        pool.clear();
        checkpoint();
    }

    void sign() {
        // The one-cell guard encloses a connected exterior apron. Negative values
        // temporarily mark visited samples so the flood needs only a frontier.
        for (int z = 0; z < nz; ++z)
            for (int y = 0; y < ny; ++y) {
                auto* line = field.data() + z * plane + y * nx;
                if (!z || z == nz - 1 || !y || y == ny - 1)
                    std::fill_n(line, nx, 0.f);
                else
                    line[0] = line[nx - 1] = 0.f;
            }
        const int start = plane + nx + 1;
        std::deque<int> frontier{start};
        field[start] *= -1;
        while (!frontier.empty()) {
            const int i = frontier.front();
            frontier.pop_front();
            for (int j : {i - 1, i + 1, i - nx, i + nx, i - plane, i + plane}) {
                if (field[j] <= radius * radius) continue;
                field[j] *= -1;
                frontier.push_back(j);
            }
        }
        // Never place a crossing exactly at a lattice point. Enclosed empty
        // regions are solid, not a second surface coincident with the outside.
        for (auto& d : field)
            d = d < 0                 ? std::max(1e-3f, std::sqrt(-d) - radius)
                : d > radius * radius ? -radius
                                      : std::min(-1e-3f, std::sqrt(d) - radius);
    }

    Mesh extract() const {
        // The same six tetrahedra per cube give adjacent cubes matching diagonals.
        // Their seven possible edge directions need only two rolling z slices.
        using Links = std::array<std::uint32_t, 7>;
        std::vector<Links> links(2 * plane);
        const int offset[8] = {0, 1, nx, nx + 1, plane, plane + 1, plane + nx, plane + nx + 1};
        constexpr int chain[6][2] = {{1, 3}, {1, 5}, {2, 3}, {2, 6}, {4, 5}, {4, 6}};
        Mesh mesh;
        for (int z = 1; z < nz - 2; ++z) {
            std::fill_n(links.begin() + ((z + 1) % 2) * plane, plane, Links{});
            for (int y = 1; y < ny - 2; ++y)
                for (int x = 1; x < nx - 2; ++x) {
                    const int base = z * plane + y * nx + x;
                    float d[8];
                    int mask = 0;
                    for (int k = 0; k < 8; ++k) {
                        d[k] = field[base + offset[k]];
                        if (d[k] < 0) mask |= 1 << k;
                    }
                    if (mask == 0 || mask == 255) continue;
                    const auto vertex = [&](int a, int b) {
                        if (a > b) std::swap(a, b);
                        auto& id = links[(base + offset[a]) % (2 * plane)][(a ^ b) - 1];
                        if (!id) {
                            const float t = d[a] / (d[a] - d[b]);
                            Point p{float(x), float(y), float(z)};
                            for (int i = 0; i < 3; ++i) {
                                const int bit = 1 << i;
                                const float delta = (a & bit) ? 1.f : (b & bit) ? t : 0.f;
                                p[i] = origin[i] + (p[i] + delta) * step;
                            }
                            mesh.vertices.push_back(p);
                            id = static_cast<std::uint32_t>(mesh.vertices.size());
                        }
                        return id - 1;
                    };
                    for (auto [u, v] : chain) {
                        int in[4], out[4], a = 0, b = 0;
                        for (int k : {0, u, v, 7}) {
                            if (d[k] < 0)
                                in[a++] = k;
                            else
                                out[b++] = k;
                        }
                        if (a == 1 || b == 1) {
                            const int single = a == 1 ? in[0] : out[0];
                            const auto* other = a == 1 ? out : in;
                            mesh.faces.push_back({vertex(single, other[0]), vertex(single, other[1]),
                                                  vertex(single, other[2])});
                        } else if (a == 2) {
                            const auto p = vertex(in[0], out[0]), q = vertex(in[0], out[1]);
                            const auto r = vertex(in[1], out[1]), s = vertex(in[1], out[0]);
                            mesh.faces.push_back({p, q, r});
                            mesh.faces.push_back({p, r, s});
                        }
                    }
                }
        }
        if (mesh.faces.empty()) throw std::runtime_error("no surface in dual grid");
        return mesh;
    }
};
} // namespace

Mesh solid_surface(const Mesh& grid) {
    if (grid.faces.empty() || grid.vertices.empty()) throw std::runtime_error("empty dual grid");
    Volume volume(grid);
    volume.rasterize(grid);
    volume.sign();
    return volume.extract();
}
} // namespace pi3d
