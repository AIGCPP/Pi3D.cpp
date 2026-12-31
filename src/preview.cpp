#include "shading.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <system_error>

#include <png.h>

namespace pi3d {
namespace {
constexpr int side = 768, raster = 2 * side;

float dot(Point a, Point b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
Point cross(Point a, Point b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
Point unit(Point p) {
    const float length = std::sqrt(dot(p, p));
    if (length > 0)
        for (auto& x : p)
            x /= length;
    return p;
}

struct View {
    Point right, up, eye;
    explicit View(bool pixal) {
        constexpr float degree = std::numbers::pi_v<float> / 180;
        const float yaw = pixal ? 0 : 73 * degree, pitch = 15 * degree;
        right = {std::cos(yaw), 0, -std::sin(yaw)};
        eye = {std::sin(yaw) * std::cos(pitch), std::sin(pitch), std::cos(yaw) * std::cos(pitch)};
        up = cross(eye, right);
    }
    Point project(Point p) const { return {dot(p, right), dot(p, up), dot(p, eye)}; }
};

struct Hit {
    float depth = -std::numeric_limits<float>::infinity();
    Texel sample{UINT32_MAX, 0, 0};
};

// Fit the projected silhouette, not the corners of a world-space bounding box.
std::vector<Hit> rasterize(const Mesh& mesh, const View& view) {
    std::vector<Point> screen;
    screen.reserve(mesh.vertices.size());
    Point lo = view.project(mesh.vertices.front()), hi = lo;
    for (auto vertex : mesh.vertices) {
        const auto p = view.project(vertex);
        screen.push_back(p);
        for (int k = 0; k < 2; ++k) {
            if (!std::isfinite(p[k])) throw std::invalid_argument("invalid preview position");
            lo[k] = std::min(lo[k], p[k]);
            hi[k] = std::max(hi[k], p[k]);
        }
    }
    const double span = std::max(double(hi[0]) - lo[0], double(hi[1]) - lo[1]);
    if (span == 0) throw std::invalid_argument("empty preview bounds");
    const double scale = .88 * raster / span;
    for (auto& p : screen) {
        p[0] = (raster - 1) * .5 + (p[0] - .5 * (double(lo[0]) + hi[0])) * scale;
        p[1] = (raster - 1) * .5 - (p[1] - .5 * (double(lo[1]) + hi[1])) * scale;
    }

    std::vector<Hit> hits(raster * raster);
    bool visible = false;
    for (std::uint32_t i = 0; i < mesh.faces.size(); ++i) {
        const auto [a, b, c] = mesh.faces[i];
        const auto [x0, y0, z0] = screen.at(a);
        const auto [x1, y1, z1] = screen.at(b);
        const auto [x2, y2, z2] = screen.at(c);
        const double dx1 = x1 - x0, dy1 = y1 - y0, dx2 = x2 - x0, dy2 = y2 - y0;
        const double det = dx1 * dy2 - dx2 * dy1;
        if (det == 0) continue;
        const double inv = 1 / det;
        const int left = int(std::ceil(std::min({x0, x1, x2}))), right = int(std::max({x0, x1, x2}));
        const int top = int(std::ceil(std::min({y0, y1, y2}))), bottom = int(std::max({y0, y1, y2}));
        for (int y = top; y <= bottom; ++y) {
            for (int x = left; x <= right; ++x) {
                const double u = ((x - x0) * dy2 - (y - y0) * dx2) * inv;
                const double v = ((y - y0) * dx1 - (x - x0) * dy1) * inv;
                if (u < 0 || v < 0 || u + v > 1) continue;
                const float z = z0 + u * (z1 - z0) + v * (z2 - z0);
                auto& hit = hits[y * raster + x];
                if (z > hit.depth) {
                    hit = {z, {i, float(u), float(v)}};
                    visible = true;
                }
            }
        }
    }
    if (!visible) throw std::invalid_argument("no visible preview triangles");
    return hits;
}

const auto linear = [] {
    std::array<float, 256> table;
    for (std::size_t i = 0; i < table.size(); ++i) {
        const float x = i / 255.f;
        table[i] = x <= .04045f ? x / 12.92f : std::pow((x + .055f) / 1.055f, 2.4f);
    }
    return table;
}();

Point illuminate(const Atlas& atlas, const Maps& maps, const View& view, Texel hit) {
    if (hit.face == UINT32_MAX) return {linear[118], linear[118], linear[118]};
    const auto [a, b, c] = atlas.mesh.faces[hit.face];
    const auto interpolate = [&](const auto& values) {
        auto p = values[a];
        for (std::size_t k = 0; k < p.size(); ++k)
            p[k] += hit.b * (values[b][k] - p[k]) + hit.c * (values[c][k] - p[k]);
        return p;
    };

    // glTF UVs start at the top left. Decode only base color before filtering.
    const auto [u, v] = interpolate(atlas.uv);
    const float x = std::clamp(u * maps.side - .5f, 0.f, float(maps.side - 1));
    const float y = std::clamp(v * maps.side - .5f, 0.f, float(maps.side - 1));
    const float fx = x - int(x), fy = y - int(y);
    Point base{}, orm{}, detail{};
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
            const int col = std::min(int(x) + i, maps.side - 1), row = std::min(int(y) + j, maps.side - 1);
            const float w = (i ? fx : 1 - fx) * (j ? fy : 1 - fy);
            for (int k = 0; k < 3; ++k) {
                const int index = 3 * (row * maps.side + col) + k;
                base[k] += w * linear[maps.base[index]];
                orm[k] += w * (maps.orm[index] / 255.f);
                detail[k] += w * (maps.normal[index] / 127.5f - 1);
            }
        }
    }

    auto n = unit(interpolate(atlas.normals));
    const auto [tx, ty, tz, sign] = interpolate(atlas.tangents);
    Point t{tx, ty, tz};
    const float d = dot(n, t);
    for (int k = 0; k < 3; ++k)
        t[k] -= d * n[k];
    t = unit(t);
    const auto bitangent = cross(n, t);
    if (sign < 0) detail[1] = -detail[1];
    for (int k = 0; k < 3; ++k)
        n[k] = detail[0] * t[k] + detail[1] * bitangent[k] + detail[2] * n[k];
    n = unit(view.project(n));
    if (n[2] < 0)
        for (auto& x : n)
            x = -x;

    // A broad upper-left key and a weaker edge light, both relative to the camera.
    static const auto key = unit({-.48f, .72f, .6f});
    static const auto half = unit({key[0], key[1], key[2] + 1});
    const auto [ao, roughness, metal] = orm;
    const float gloss = 1 - roughness;
    const float rim = std::max(0.f, dot(n, {.8f, .45f, -.4f}));
    const float diffuse = .42f + .14f * n[1] + .98f * std::max(0.f, dot(n, key)) + .3f * rim;
    const float specular = (.3f + 2 * gloss) * std::pow(std::max(0.f, dot(n, half)), 8 + 96 * gloss * gloss);
    for (auto& color : base) {
        const float reflectance = .04f * (1 - metal) + color * metal;
        color = (.45f + .55f * ao) * (color * diffuse * (1 - .2f * metal) + reflectance * specular);
    }
    return base;
}
} // namespace

void write_preview(const std::filesystem::path& output, const Atlas& atlas, const Maps& maps, bool pixal) {
    const auto count = atlas.mesh.vertices.size();
    if (!count || atlas.mesh.faces.empty() || atlas.mesh.faces.size() >= UINT32_MAX ||
        atlas.uv.size() != count || atlas.normals.size() != count || atlas.tangents.size() != count)
        throw std::invalid_argument("incomplete preview atlas");
    if (maps.side < 1 || maps.side > 4096 || maps.base.size() != std::size_t(maps.side) * maps.side * 3 ||
        maps.orm.size() != maps.base.size() || maps.normal.size() != maps.base.size())
        throw std::invalid_argument("invalid preview textures");

    const View view(pixal);
    const auto hits = rasterize(atlas.mesh, view);
    std::vector<png_uint_16> rgb(side * side * 3);
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            Point sum{};
            for (int offset : {0, 1, raster, raster + 1}) {
                const auto& hit = hits[2 * (y * raster + x) + offset];
                const auto color = illuminate(atlas, maps, view, hit.sample);
                for (int k = 0; k < 3; ++k)
                    sum[k] += color[k];
            }
            for (int k = 0; k < 3; ++k)
                rgb[3 * (y * side + x) + k] = png_uint_16(std::clamp(sum[k] * .25f, 0.f, 1.f) * 65535 + .5f);
        }
    }

    // Resolve coverage in linear light; libpng converts the result to 8-bit sRGB.
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    image.width = image.height = side;
    image.format = PNG_FORMAT_LINEAR_RGB;
    auto* file = std::fopen(output.c_str(), "wbx");
    if (!file) throw std::system_error(errno, std::generic_category(), output.string());
    const bool ok = png_image_write_to_stdio(&image, file, 1, rgb.data(), 0, nullptr);
    if (std::fclose(file) != 0 || !ok) {
        std::filesystem::remove(output);
        throw std::runtime_error("Failed to write " + output.string() + ": " + image.message);
    }
}
} // namespace pi3d
