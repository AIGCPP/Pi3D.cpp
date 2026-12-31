#include "cascade.hpp"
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
  pi3d mesh WEIGHTS SHAPE_VAE FEATURES_DIR OUTPUT.glb [--resolution 512|1024]
            [--shape-seed 42] [--faces 180000] [--vram-mib N] [--stages NEW_DIR]
  pi3d export trellis|pixal SHAPE_VAE STAGES_DIR OUTPUT.glb
              [--resolution 512|1024] [--faces 180000] [--vram-mib N]

Batch-one TRELLIS.2 or Pixal3D inference. Weights, features and latents use safetensors.
INPUT: F32 noise [1,32,16,16,16] and context [1,L,1024]. L=1029 for TRELLIS.2;
Pixal3D needs L=5 and F32 projection [1,4096,1024]. See tools/condition.py.
OUTPUT: velocity [1,8,16,16,16] or sampled latent_tensor [1,32,16,16,16].
mesh uses tools/condition.py --shape features and writes an untextured Y-up GLB.
1024 (default) refines the 512 pass. The input features provide structure noise;
--shape-seed seeds both native shape passes. --stages saves tensors for parity checks
and re-export without resampling. --faces is a target; geometry preservation can stop reduction early.
--vram-mib limits engine allocations, excluding the CUDA context and library allocations.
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
        if (command == "mesh" || command == "export") {
            if (argc < 6 || argc % 2) throw std::invalid_argument(usage);
            const bool saved = command == "export";
            pi3d::Reconstruction job;
            job.vae = argv[3];
            job.output = argv[5];
            const std::string_view family = argv[2];
            if (saved) {
                if (family != "trellis" && family != "pixal")
                    throw std::invalid_argument("expected trellis or pixal");
                job.stages = argv[4];
            } else {
                job.weights = argv[2];
                job.features = argv[4];
            }
            for (int i = 6; i < argc; i += 2) {
                const std::string_view option = argv[i];
                if (option == "--resolution") {
                    job.resolution = number(argv[i + 1], 512, 1024);
                    if (job.resolution != 512 && job.resolution != 1024)
                        throw std::invalid_argument("resolution must be 512 or 1024");
                } else if (option == "--vram-mib")
                    job.budget = std::size_t(number(argv[i + 1], 1, 1048576)) << 20;
                else if (option == "--faces")
                    job.faces = number<std::uint32_t>(argv[i + 1], 1, UINT32_MAX);
                else if (!saved && option == "--shape-seed")
                    job.seed = number<std::uint32_t>(argv[i + 1], 0, UINT32_MAX);
                else if (!saved && option == "--stages")
                    job.stages = argv[i + 1];
                else
                    throw std::invalid_argument("unexpected mesh option: " + std::string(option));
            }
            if (saved)
                pi3d::export_shape(job, family == "pixal");
            else
                pi3d::reconstruct(job);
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
