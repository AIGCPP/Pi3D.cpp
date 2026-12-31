#include "geometry.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace pi3d {
namespace {

constexpr std::uint32_t kEmpty = std::numeric_limits<std::uint32_t>::max();
constexpr std::array<Cell, 3> kBasis{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};

std::size_t hash_cell(Cell c) noexcept {
    std::uint64_t h = static_cast<std::uint32_t>(c.x);
    h = (h * 0x9e3779b97f4a7c15ULL) ^ static_cast<std::uint32_t>(c.y);
    h = (h * 0xbf58476d1ce4e5b9ULL) ^ static_cast<std::uint32_t>(c.z);
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
    return static_cast<std::size_t>(h ^ (h >> 31));
}

double sigmoid(double x) noexcept {
    if (x >= 0.0) return 1.0 / (1.0 + std::exp(-x));
    const double e = std::exp(x);
    return e / (1.0 + e);
}

double softplus(double x) noexcept {
    return x > 0.0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x));
}

bool split_diag02(double x0, double x1, double x2, double x3) noexcept {
    const double p02 = softplus(x0) * softplus(x2);
    const double p13 = softplus(x1) * softplus(x3);
    if (p02 > 0.0 && p13 > 0.0) return p02 > p13;
    auto lsp = [](double x) noexcept { return x < -37.0 ? x : std::log(softplus(x)); };
    return lsp(x0) + lsp(x2) > lsp(x1) + lsp(x3);
}

} // namespace

Mesh dual_mesh(const Field& field, int resolution, bool pixal) {
    if (resolution <= 0) throw std::invalid_argument("resolution must be positive");
    const std::size_t n = field.cells.size();
    if (n == 0 || n >= kEmpty || n > (std::numeric_limits<std::size_t>::max() >> 2)) {
        throw std::invalid_argument("invalid active cell count");
    }
    if (field.logits.size() / 7 != n || field.logits.size() % 7 != 0) {
        throw std::invalid_argument("logits must have shape [N, 7]");
    }

    const std::uint32_t count = static_cast<std::uint32_t>(n);
    const std::size_t mask = std::bit_ceil(n * 2) - 1;
    std::vector<std::uint32_t> table(mask + 1, kEmpty);
    const auto find_slot = [&](Cell target) noexcept -> std::uint32_t& {
        std::size_t slot = hash_cell(target) & mask;
        while (table[slot] != kEmpty && field.cells[table[slot]] != target) {
            slot = (slot + 1) & mask;
        }
        return table[slot];
    };

    Mesh mesh;
    mesh.vertices.resize(n);
    const float* logits = field.logits.data();
    const double res = static_cast<double>(resolution);
    const auto pos = [res](int g, float t) noexcept {
        return (static_cast<double>(g) + (2.0 * sigmoid(t) - 0.5)) / res - 0.5;
    };

    for (std::uint32_t i = 0; i < count; ++i) {
        const Cell c = field.cells[i];
        if (c.x < 0 || c.x >= resolution || c.y < 0 || c.y >= resolution || c.z < 0 || c.z >= resolution) {
            throw std::invalid_argument("cell coordinate out of range");
        }
        const float* l = logits + static_cast<std::size_t>(i) * 7;
        for (int k = 0; k < 7; ++k) {
            if (!std::isfinite(l[k])) throw std::invalid_argument("non-finite logit");
        }
        std::uint32_t& slot = find_slot(c);
        if (slot != kEmpty) throw std::invalid_argument("duplicate cell coordinate");
        slot = i;

        const double vx = pos(c.x, l[0]), vy = pos(c.y, l[1]), vz = pos(c.z, l[2]);
        mesh.vertices[i] =
            pixal ? Point{static_cast<float>(vx), static_cast<float>(vy), static_cast<float>(vz)}
                  : Point{static_cast<float>(vx), static_cast<float>(vz), static_cast<float>(-vy)};
    }

    const auto w = [logits](std::uint32_t idx) noexcept {
        return logits[static_cast<std::size_t>(idx) * 7 + 6];
    };
    mesh.faces.reserve(n * 2);
    for (std::uint32_t i = 0; i < count; ++i) {
        const float* l = logits + static_cast<std::size_t>(i) * 7;
        const Cell c = field.cells[i];
        for (std::size_t axis = 0; axis < 3; ++axis) {
            if (!(l[3 + axis] > 0.0f)) continue;
            const Cell ea = kBasis[(axis + 2) % 3], eb = kBasis[(axis + 1) % 3];
            const Cell c2{c.x + ea.x + eb.x, c.y + ea.y + eb.y, c.z + ea.z + eb.z};
            if (c2.x >= resolution || c2.y >= resolution || c2.z >= resolution) continue;
            const std::uint32_t v1 = find_slot({c.x + ea.x, c.y + ea.y, c.z + ea.z});
            const std::uint32_t v2 = v1 != kEmpty ? find_slot(c2) : kEmpty;
            const std::uint32_t v3 = v2 != kEmpty ? find_slot({c.x + eb.x, c.y + eb.y, c.z + eb.z}) : kEmpty;
            if (v3 == kEmpty) continue;

            if (split_diag02(l[6], w(v1), w(v2), w(v3))) {
                mesh.faces.push_back({i, v1, v2});
                mesh.faces.push_back({i, v2, v3});
            } else {
                mesh.faces.push_back({i, v1, v3});
                mesh.faces.push_back({v3, v1, v2});
            }
        }
    }

    if (mesh.faces.empty()) throw std::runtime_error("no faces extracted");
    return mesh;
}

} // namespace pi3d
