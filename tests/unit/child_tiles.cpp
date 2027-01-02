#include "kernels/child_tiles.hpp"

#include <cstring>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
constexpr int offsets[]{0, 0, 2, 2, 4, 5};
constexpr float source[][2]{{1, -0.f}, {2, 0.f}, {3, -4}, {5, 6}, {-0.f, 7}};

void gather() {
    pi3d::ChildTiles cache(offsets, 2, 2 * sizeof(source[0])); // One full tile.
    int produced = 0;
    auto read = [&](std::initializer_list<int> rows) {
        std::vector<float> packed(2 * rows.size());
        cache.read(rows, packed.data(), [&](int tile, float* out) {
            ++produced;
            const int count = offsets[tile + 1] - offsets[tile];
            std::memcpy(out, source[offsets[tile]], count * sizeof(source[0]));
        });
        int i = 0;
        for (int row : rows) {
            if (std::memcmp(packed.data() + 2 * i++, source[row], sizeof(source[0])))
                throw std::runtime_error("gather changed child row order or bits");
        }
    };
    read({3, 0, 4, 2, 1, 4, 0});
    if (produced != 3) throw std::runtime_error("expected one production per requested tile");

    read({0});
    produced = 0;
    read({1});
    if (produced) throw std::runtime_error("recomputed a resident tile");
    read({2});
    read({0});
    if (produced != 2) throw std::runtime_error("expected eviction and reload with one tile of storage");
}

void producer_failure() {
    pi3d::ChildTiles cache(offsets, 2, 2 * sizeof(source[0]));
    const int rows[]{0};
    float packed[2]{};
    try {
        cache.read(rows, packed, [](int, float*) { throw std::domain_error("producer failed"); });
    } catch (const std::domain_error&) {
        return;
    }
    throw std::runtime_error("lost producer exception");
}
} // namespace

int main() try {
    gather();
    producer_failure();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
