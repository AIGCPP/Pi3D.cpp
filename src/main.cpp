#include "cascade.hpp"
#include "structure.hpp"
#include "vision.hpp"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <unordered_map>

#include <charconv>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
constexpr const char* usage = R"(Usage:
  pi3d probe
  pi3d image trellis|pixal MODELS_DIR IMAGE OUTPUT.glb
             [--resolution 512|1024] [--texture 1024|2048|4096] [--seed 42]
             [--faces 180000] [--vram-mib N] [--stages NEW_DIR]
  pi3d paint trellis|pixal MODELS_DIR IMAGE STAGES_DIR OUTPUT.glb
             [--resolution 512|1024] [--texture 1024|2048|4096] [--seed 42]
             [--faces 180000] [--vram-mib N]
  pi3d inspect WEIGHTS
  pi3d predict WEIGHTS INPUT OUTPUT [--timestep 1000] [--vram-mib N]
  pi3d sample WEIGHTS INPUT OUTPUT [--steps 12] [--vram-mib N]
  pi3d mesh WEIGHTS SHAPE_VAE FEATURES_DIR OUTPUT.glb [--resolution 512|1024]
            [--shape-seed 42] [--faces 180000] [--vram-mib N] [--stages NEW_DIR]
  pi3d export trellis|pixal SHAPE_VAE STAGES_DIR OUTPUT.glb
              [--resolution 512|1024] [--faces 180000] [--vram-mib N]

Batch-one TRELLIS.2 or Pixal3D inference. Weights, features and latents use safetensors.
probe runs a CUDA kernel and reports its device and available memory as JSON.
image and paint also accept --preview NEW.png (768x768 model render), --fill 0.5..1
(subject fraction, default 1/1.1) and repeatable --weight BASENAME.safetensors=ABSOLUTE_PATH
to use individual files in place of the corresponding files in MODELS_DIR.
image reconstructs a PNG or JPEG as a Y-up GLB with embedded base color, ORM and normal maps.
paint reuses the shape saved by image or mesh, without writing into STAGES_DIR. Match the
family, --resolution and --faces used for the original mesh. Texture size defaults to 2048.
With image, --stages also saves the foreground crop and vision features locally.
MODELS_DIR uses diffusion_models/{trellis_2,pixal3d}_int8_convrot, vae/trellis_2_{shape,texture}_vae_bf16,
clip_vision/dino_v3_L_naf_fp32, background_removal/birefnet (opaque inputs only) and
geometry_estimation/moge_2_vitl_normal_fp16 (Pixal3D only), all with the .safetensors suffix.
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

void probe() {
    int id = 0;
    cudaDeviceProp device{};
    pi3d::check(cudaGetDevice(&id));
    pi3d::check(cudaGetDeviceProperties(&device, id));
    // A driver can enumerate an adapter even if this build cannot run kernels on it.
    const float input = 0;
    auto pixel = pi3d::vision::upload({&input, 1}, 1, 1);
    pi3d::vision::activate(pixel, pi3d::vision::Activation::sigmoid);
    if (pixel.host()[0] != .5f) throw std::runtime_error("CUDA kernel probe failed");
    std::size_t free, total;
    pi3d::check(cudaMemGetInfo(&free, &total));
    const nlohmann::json result{{"protocol", 1},
                                {"cuda", true},
                                {"device", device.name},
                                {"vramMiB", total >> 20},
                                {"freeMiB", free >> 20}};
    std::cout << result.dump() << '\n';
}
} // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view command = argc > 1 ? argv[1] : "";
        if (command == "--help") {
            std::cout << usage;
            return 0;
        }
        if (command == "probe" && argc == 2) {
            probe();
            return 0;
        }
        if (command == "inspect" && argc == 3) {
            pi3d::inspect(argv[2]);
            return 0;
        }
        const bool paint = command == "paint";
        const bool native = paint || command == "image";
        if (native || command == "mesh" || command == "export") {
            const int first = paint ? 7 : 6;
            if (argc < first || (argc - first) % 2) throw std::invalid_argument(usage);
            const bool saved = command == "export";
            pi3d::Reconstruction job;
            job.output = argv[first - 1];
            const std::string_view family = argv[2];
            if ((saved || native) && family != "trellis" && family != "pixal")
                throw std::invalid_argument("expected trellis or pixal");
            std::unordered_map<std::string, std::filesystem::path*> defaults;
            if (native) {
                const std::filesystem::path root(argv[3]);
                job.pixal = family == "pixal";
                job.weights =
                    root / "diffusion_models" /
                    (job.pixal ? "pixal3d_int8_convrot.safetensors" : "trellis_2_int8_convrot.safetensors");
                job.vae = root / "vae/trellis_2_shape_vae_bf16.safetensors";
                job.texture_vae = root / "vae/trellis_2_texture_vae_bf16.safetensors";
                job.vision = root / "clip_vision/dino_v3_L_naf_fp32.safetensors";
                job.foreground = root / "background_removal/birefnet.safetensors";
                if (job.pixal) job.camera = root / "geometry_estimation/moge_2_vitl_normal_fp16.safetensors";
                for (auto* file :
                     {&job.weights, &job.vae, &job.texture_vae, &job.vision, &job.foreground, &job.camera})
                    if (!file->empty()) defaults.emplace(file->filename().string(), file);
                job.image = argv[4];
                if (job.image.empty()) throw std::invalid_argument("empty image path");
                if (paint) {
                    job.reuse = argv[5];
                    if (job.reuse.empty()) throw std::invalid_argument("empty stages path");
                }
            } else {
                job.vae = argv[3];
                if (saved)
                    job.stages = argv[4];
                else {
                    job.weights = argv[2];
                    job.features = argv[4];
                }
            }
            for (int i = first; i < argc; i += 2) {
                const std::string_view option = argv[i];
                if (option == "--resolution") {
                    job.resolution = number(argv[i + 1], 512, 1024);
                    if (job.resolution != 512 && job.resolution != 1024)
                        throw std::invalid_argument("resolution must be 512 or 1024");
                } else if (option == "--vram-mib")
                    job.budget = std::size_t(number(argv[i + 1], 1, 1048576)) << 20;
                else if (option == "--faces")
                    job.faces = number<std::uint32_t>(argv[i + 1], 1, UINT32_MAX);
                else if (native && option == "--fill")
                    job.fill = number(argv[i + 1], .5, 1.);
                else if (native && option == "--preview") {
                    job.preview = argv[i + 1];
                    if (job.preview.empty()) throw std::invalid_argument("empty preview path");
                } else if (native && option == "--weight") {
                    const std::string argument(argv[i + 1]);
                    const auto eq = argument.find('=');
                    const auto name = argument.substr(0, eq);
                    auto target = defaults.extract(name);
                    if (eq == std::string::npos || target.empty())
                        throw std::invalid_argument("expected one override per model file");
                    const std::filesystem::path path(argument.substr(eq + 1));
                    if (!path.is_absolute()) throw std::invalid_argument("weight override must be absolute");
                    *target.mapped() = path;
                } else if (native && option == "--texture") {
                    job.texture = number(argv[i + 1], 1024, 4096);
                    if (job.texture != 1024 && job.texture != 2048 && job.texture != 4096)
                        throw std::invalid_argument("texture must be 1024, 2048 or 4096");
                } else if (!saved && option == (native ? "--seed" : "--shape-seed"))
                    job.seed = number<std::uint32_t>(argv[i + 1], 0, UINT32_MAX);
                else if (!saved && !paint && option == "--stages")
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
