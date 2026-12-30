#pragma once

#include <cstddef>
#include <filesystem>

namespace pi3d {
struct Request {
    std::filesystem::path weights, input, output;
    std::size_t budget = 0;
    int steps = 0;
    float timestep = 1000.f;
};

void inspect(const std::filesystem::path& path);
void run(const Request& request);
} // namespace pi3d
