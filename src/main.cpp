#include "structure.hpp"

#include <charconv>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
constexpr const char* usage = R"(Usage:
  pi3d inspect WEIGHTS
  pi3d predict WEIGHTS INPUT OUTPUT [--timestep 1000] [--vram-mib N]
  pi3d sample WEIGHTS INPUT OUTPUT [--steps 12] [--vram-mib N]

Batch-one TRELLIS.2 or Pixal3D structure inference. All files are safetensors.
INPUT: F32 noise [1,32,16,16,16] and context [1,L,1024]. L=1029 for TRELLIS.2;
Pixal3D needs L=5 and F32 projection [1,4096,1024]. See tools/condition.py.
OUTPUT: velocity [1,8,16,16,16] or sampled latent_tensor [1,32,16,16,16].
--vram-mib limits the engine arena, excluding the CUDA context and library allocations.
)";

template <class T> T number(std::string_view text, T min, T max) {
    T v{};
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, v);
    if (result.ec != std::errc{} || result.ptr != end || !(v >= min && v <= max))
        throw std::invalid_argument("invalid numeric argument: " + std::string(text));
    return v;
}
} // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view command = argc > 1 ? argv[1] : "";
        if (command == "--help") {
            std::cout << usage;
            return 0;
        }
        if (command == "inspect" && argc == 3) {
            pi3d::inspect(argv[2]);
            return 0;
        }
        if ((command != "predict" && command != "sample") || argc < 5 || argc % 2 != 1)
            throw std::invalid_argument(usage);
        pi3d::Request job{argv[2], argv[3], argv[4]};
        if (command == "sample") job.steps = 12;
        for (int i = 5; i < argc; i += 2) {
            const std::string_view option = argv[i];
            if (option == "--steps" && job.steps)
                job.steps = number(argv[i + 1], 1, 1000);
            else if (option == "--timestep" && !job.steps)
                job.timestep = number(argv[i + 1], 0.f, 1000.f);
            else if (option == "--vram-mib")
                job.budget = std::size_t(number(argv[i + 1], 1, 1048576)) << 20;
            else
                throw std::invalid_argument("unexpected option: " + std::string(option));
        }
        pi3d::run(job);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "pi3d: " << e.what() << '\n';
        return 1;
    }
}
