#include "pipeline/cascade.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using namespace pi3d;
void require(bool condition, const char* why) {
    if (!condition) throw std::runtime_error(why);
}

void refinement() {
    const std::vector<Cell> cells{{511, 511, 511}, {0, 0, 0}, {6, 7, 8}, {7, 7, 7}};
    require(refine_cells(cells, false) == std::vector<Cell>{{0, 0, 0}, {0, 0, 1}, {63, 63, 63}},
            "TRELLIS cell floor");
    require(refine_cells(cells, true) == std::vector<Cell>{{0, 0, 0}, {1, 1, 1}, {63, 63, 63}},
            "Pixal cell rounding");
}

void extraction() {
    // Unsorted cells on the X-normal plane. The quad loop is 2,0,3,1.
    Field field{{{4, 3, 3}, {4, 4, 2}, {4, 3, 2}, {4, 4, 3}}, std::vector<float>(28)};
    field.logits[2 * 7 + 3] = 1;
    const auto pixal = dual_mesh(field, 512, true);
    require(pixal.faces == std::vector<Face>{{2, 0, 1}, {1, 0, 3}}, "equal weights must split diagonal 13");
    field.logits[2 * 7 + 6] = 1000;
    const auto trellis = dual_mesh(field, 512, false);
    require(trellis.faces == std::vector<Face>{{2, 0, 3}, {2, 3, 1}}, "learned diagonal 02");
    const auto [x, y, z] = pixal.vertices[2];
    require(x == 4.5f / 512 - .5f && y == 3.5f / 512 - .5f && z == 2.5f / 512 - .5f, "wrong dual vertex");
    require(trellis.vertices[2] == Point{x, z, -y}, "Z-up to Y-up rotation");
    // Adjacent flattened addresses must not create faces between z=511 and z=0.
    field.cells = {{4, 4, 0}, {4, 4, 511}, {4, 3, 511}, {4, 5, 0}};
    try {
        dual_mesh(field, 512, true);
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("wrapped a quad across the grid boundary");
}
} // namespace

int main() try {
    refinement();
    extraction();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
