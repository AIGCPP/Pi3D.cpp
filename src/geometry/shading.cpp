#include "shading.hpp"
#include "runtime/runtime.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <thread>
#include <utility>

namespace pi3d {
namespace {
using Index = std::uint32_t;
constexpr Index none = std::numeric_limits<Index>::max();

Point operator+(Point a, Point b) {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}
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
Point unit(Point v) {
    const float d = dot(v, v);
    return d > 0 ? v * (1 / std::sqrt(d)) : Point{};
}
template <class T> T interpolate(const std::vector<T>& values, Face f, Texel t) {
    T result;
    for (std::size_t k = 0; k < result.size(); ++k)
        result[k] = values[f[0]][k] * (1 - t.b - t.c) + values[f[1]][k] * t.b + values[f[2]][k] * t.c;
    return result;
}
Point normal(const Mesh& mesh, const std::vector<Point>& normals, Face f, Texel t) {
    auto n = interpolate(normals, f, t);
    if (dot(n, n) == 0) {
        const auto a = mesh.vertices[f[0]];
        n = cross(mesh.vertices[f[1]] - a, mesh.vertices[f[2]] - a);
    }
    return unit(n);
}

struct Direction {
    Point d, inverse;
    std::array<unsigned, 3> negative;
    explicit Direction(Point v = {}) : d(v) {
        for (int k = 0; k < 3; ++k) {
            inverse[k] = d[k] == 0 ? 0 : 1 / d[k];
            negative[k] = d[k] < 0;
        }
    }
};

struct Node {
    Point bounds[2];
    // Leaves store a triangle range. For an internal node the upper child
    // follows immediately, first points to the lower child and -count skips both.
    Index first;
    std::int32_t count;

    Index end(Index id) const {
        return count < 0 ? static_cast<Index>(-count) : id + 1;
    }

    bool intersects(Point p, const Direction& ray, float near, float far, bool projection) const {
        for (int k = 0; k < 3; ++k) {
            const float s = ray.inverse[k];
            if (projection && s == 0) {
                if (p[k] < bounds[0][k] || p[k] > bounds[1][k]) return false;
                continue;
            }
            // No fixed sky ray is axis parallel; its sign selects the entry plane.
            const auto sign = projection ? 0 : ray.negative[k];
            const float a = (bounds[sign][k] - p[k]) * s, b = (bounds[1 - sign][k] - p[k]) * s;
            near = std::max(near, projection ? std::min(a, b) : a);
            far = std::min(far, projection ? std::max(a, b) : b);
        }
        return near <= far;
    }

    float distance2(Point p) const {
        float sum = 0;
        for (int k = 0; k < 3; ++k) {
            const float d = p[k] - std::clamp(p[k], bounds[0][k], bounds[1][k]);
            sum += d * d;
        }
        return sum;
    }
};

struct Triangle {
    Point a, u, v; // One vertex and the two edges from it.
    Index face;

    void closest(Point p, Texel& hit, float& best) const {
        const auto q = p - a, n = cross(u, v);
        const float area2 = dot(n, n);
        const float b = dot(cross(q, v), n), c = dot(cross(u, q), n);
        auto consider = [&](float s, float t) {
            const auto delta = q - u * s - v * t;
            const float d = dot(delta, delta);
            if (d < best) {
                best = d;
                hit = {face, s, t};
            }
        };
        if (b >= 0 && c >= 0 && b + c <= area2) {
            consider(b / area2, c / area2);
        } else {
            auto along = [](Point r, Point e) { return std::clamp(dot(r, e) / dot(e, e), 0.f, 1.f); };
            consider(along(q, u), 0);
            consider(0, along(q, v));
            const float t = along(q - u, v - u);
            consider(1 - t, t);
        }
    }
};

// Keep edges in leaf order: the inner loop of an occlusion ray never needs to
// chase indices into the multi-million-vertex source mesh.
struct Surface {
    static constexpr Index leaf_size = 6;
    std::vector<Triangle> triangles;
    std::vector<Node> nodes;
    std::vector<Point> normals;
    float diagonal;

    explicit Surface(const Mesh& mesh) : normals(mesh.vertices.size()) {
        triangles.reserve(mesh.faces.size());
        for (Index i = 0; i < mesh.faces.size(); ++i) {
            const auto& f = mesh.faces[i];
            const auto a = mesh.vertices[f[0]], u = mesh.vertices[f[1]] - a, v = mesh.vertices[f[2]] - a;
            const auto n = cross(u, v);
            if (dot(n, n) == 0) continue;
            triangles.push_back({a, u, v, i});
            for (auto j : f)
                normals[j] = normals[j] + n;
        }
        if (triangles.empty()) throw std::invalid_argument("Cannot shade an empty surface");
        for (auto& n : normals)
            n = unit(n);
        const auto leaves = std::bit_ceil((triangles.size() + leaf_size - 1) / leaf_size);
        nodes.reserve(2 * leaves - 1);
        nodes.emplace_back();
        build(0, 0, static_cast<Index>(triangles.size()));
        const auto size = nodes[0].bounds[1] - nodes[0].bounds[0];
        diagonal = std::sqrt(dot(size, size));
    }

    void build(Index id, Index first, Index count) {
        auto lo = triangles[first].a, hi = lo;
        for (Index i = first; i < first + count; ++i) {
            const auto& t = triangles[i];
            for (int k = 0; k < 3; ++k) {
                const float a = t.a[k], b = a + t.u[k], c = a + t.v[k];
                lo[k] = std::min({lo[k], a, b, c});
                hi[k] = std::max({hi[k], a, b, c});
            }
        }
        if (count <= leaf_size) {
            nodes[id] = {{lo, hi}, first, static_cast<std::int32_t>(count)};
            return;
        }
        const auto extent = hi - lo;
        const auto axis = std::max_element(extent.begin(), extent.end()) - extent.begin();
        const auto center = [axis](const Triangle& t) { return 3 * t.a[axis] + t.u[axis] + t.v[axis]; };
        const auto begin = triangles.begin() + first;
        std::nth_element(begin, begin + count / 2, begin + count,
                         [&](const Triangle& a, const Triangle& b) { return center(a) < center(b); });
        // Lay nodes out in trace order, visiting the upper half first.
        nodes.emplace_back();
        build(id + 1, first + count / 2, count - count / 2);
        const auto child = static_cast<Index>(nodes.size());
        nodes.emplace_back();
        build(child, first, count / 2);
        // Median splits of up to UINT32_MAX triangles give at most 2^30 leaves.
        nodes[id] = {{lo, hi}, child, -static_cast<std::int32_t>(nodes.size())};
    }

    // Projection searches on both sides of the low surface, keeping the
    // nearest outward-facing hit. Visibility instead stops at any forward hit.
    template <bool projection>
    bool trace(Point p, const Direction& ray, float limit, Index id, Texel* hit = nullptr) const {
        float near = projection ? -limit : 0;
        const Index end = nodes[id].end(id);
        while (id < end) {
            const auto& node = nodes[id++];
            if (!node.intersects(p, ray, near, limit, projection)) {
                if (node.count < 0) id = static_cast<Index>(-node.count);
                continue;
            }
            if (node.count < 0) continue;
            for (Index i = node.first; i < node.first + node.count; ++i) {
                const auto& t = triangles[i];
                const auto h = cross(ray.d, t.v);
                const float det = dot(t.u, h);
                if (det == 0 || (projection && det > 0)) continue;
                const float inv = 1 / det;
                const auto delta = p - t.a;
                const float b = dot(delta, h) * inv;
                if (b < 0 || b > 1) continue;
                const auto q = cross(delta, t.u);
                const float c = dot(ray.d, q) * inv;
                if (c < 0 || b + c > 1) continue;
                const float d = dot(t.v, q) * inv;
                if (d <= near || d > limit) continue;
                if (!projection) return true;
                *hit = {t.face, b, c};
                limit = std::abs(d);
                near = -limit;
            }
        }
        return projection && hit->face != none;
    }

    void closest(Index id, Point p, Texel& hit, float& best) const {
        const auto& node = nodes[id];
        if (node.count > 0) {
            for (Index i = node.first; i < node.first + node.count; ++i)
                triangles[i].closest(p, hit, best);
            return;
        }
        Index a = node.first, b = id + 1;
        float left = nodes[a].distance2(p), right = nodes[b].distance2(p);
        if (left > right) {
            std::swap(a, b);
            std::swap(left, right);
        }
        if (left < best) closest(a, p, hit, best);
        if (right < best) closest(b, p, hit, best);
    }

    Texel project(Point p, Point n) const {
        Texel hit{none, 0, 0};
        if (!trace<true>(p, Direction(n), diagonal * .05f, 0, &hit)) {
            float best = std::numeric_limits<float>::max();
            closest(0, p, hit, best);
        }
        return hit;
    }

    using Mask = std::uint64_t;
    struct Sky {
        std::array<Direction, 64> rays;
        std::array<Mask, 3> positive{};

        Sky() {
            for (std::size_t i = 0; i < rays.size(); ++i) {
                const float z = (2 * i + 1.f) / rays.size() - 1;
                const float r = std::sqrt(1 - z * z), phi = (i + .5f) * 2.39996323f;
                rays[i] = Direction({r * std::cos(phi), r * std::sin(phi), z});
                for (int k = 0; k < 3; ++k)
                    if (rays[i].d[k] > 0) positive[k] |= Mask{1} << i;
            }
        }
    };

    Mask trace_sky(Point p, const Sky& sky, Mask unblocked) const {
        // Every ray crosses boxes containing its origin. Descend those once;
        // elsewhere, trace only directions that point toward the box.
        Index id = 0;
        while (id < nodes.size() && unblocked) {
            const auto& node = nodes[id];
            Mask possible = unblocked;
            bool inside = true;
            for (int k = 0; k < 3; ++k) {
                if (p[k] < node.bounds[0][k])
                    possible &= sky.positive[k];
                else if (p[k] > node.bounds[1][k])
                    possible &= ~sky.positive[k];
                else
                    continue;
                inside = false;
            }
            if (inside && node.count < 0) {
                ++id;
                continue;
            }
            for (; possible; possible &= possible - 1) {
                const auto i = std::countr_zero(possible);
                if (trace<false>(p, sky.rays[i], diagonal * .5f, id)) unblocked &= ~(Mask{1} << i);
            }
            id = node.end(id);
        }
        return unblocked;
    }

    float visibility(Point p, Point n) const {
        // Equal-solid-angle quadrature in world space keeps visibility
        // continuous across rotated and mirrored UV islands.
        static const Sky sky;
        const auto origin = p + n * (diagonal * .0001f);
        float weights[64], visible = 0, total = 0;
        Mask hemisphere = 0;
        for (std::size_t i = 0; i < sky.rays.size(); ++i) {
            weights[i] = dot(n, sky.rays[i].d);
            if (weights[i] <= 0) continue;
            total += weights[i];
            hemisphere |= Mask{1} << i;
        }
        // Preserve quadrature order when summing the remaining weights.
        for (Mask m = trace_sky(origin, sky, hemisphere); m; m &= m - 1)
            visible += weights[std::countr_zero(m)];
        return visible / total;
    }
};

std::uint8_t encode(float v) {
    return static_cast<std::uint8_t>(std::clamp(v, 0.f, 1.f) * 255 + .5f);
}
} // namespace

void shade(const Atlas& atlas, const Mesh& high, std::span<const Texel> samples, Maps& maps) {
    const auto& mesh = atlas.mesh;
    if (maps.orm.size() != 3 * samples.size() || maps.normal.size() != 3 * samples.size() ||
        atlas.normals.size() != mesh.vertices.size() || atlas.tangents.size() != mesh.vertices.size())
        throw std::invalid_argument("Inconsistent shading buffers");
    if (std::none_of(samples.begin(), samples.end(), [](Texel s) { return s.face != none; })) return;
    const Surface surface(high);
    auto bake_sample = [&](std::size_t i) {
        const auto sample = samples[i];
        if (sample.face == none) return;
        const auto& f = mesh.faces[sample.face];
        const auto p = interpolate(mesh.vertices, f, sample);
        const auto n = normal(mesh, atlas.normals, f, sample);
        const auto hit = surface.project(p, n);
        const auto& g = high.faces[hit.face];
        const auto q = interpolate(high.vertices, g, hit);
        const auto detail = normal(high, surface.normals, g, hit);
        maps.orm[3 * i] = encode(surface.visibility(q, detail));

        const auto tangent = interpolate(atlas.tangents, f, sample);
        const Point raw{tangent[0], tangent[1], tangent[2]};
        const auto t = unit(raw - n * dot(n, raw));
        // glTF stores the UV handedness in tangent.w; green is +B.
        const auto b = cross(n, t) * (tangent[3] < 0 ? -1.f : 1.f);
        maps.normal[3 * i] = encode(.5f + .5f * dot(detail, t));
        maps.normal[3 * i + 1] = encode(.5f + .5f * dot(detail, b));
        maps.normal[3 * i + 2] = encode(.5f + .5f * dot(detail, n));
    };

    constexpr std::size_t batch = 128;
    std::atomic<std::size_t> next{0};
    auto work = [&, control = active] {
        while (!control.stop || !control.stop(control.state)) {
            const auto begin = next.fetch_add(batch, std::memory_order_relaxed);
            if (begin >= samples.size()) return;
            const auto end = std::min(begin + batch, samples.size());
            for (auto i = begin; i < end; ++i)
                bake_sample(i);
        }
    };
    const auto count = std::min<std::size_t>(
        {32, std::thread::hardware_concurrency(), (samples.size() + batch - 1) / batch});
    std::vector<std::jthread> pool;
    for (std::size_t i = 1; i < count; ++i)
        pool.emplace_back(work);
    work();
    pool.clear();
    checkpoint();
}
} // namespace pi3d
