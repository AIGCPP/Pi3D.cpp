#include "runtime.hpp"

#include "pipeline/cascade.hpp"
#include "kernels/vision.hpp"

#include <algorithm>
#include <cuda_runtime.h>
#include <system_error>
#include <unordered_map>

namespace pi3d {
namespace fs = std::filesystem;

void set_models(Reconstruction& job, const fs::path& root, bool pixal,
                const std::vector<std::pair<std::string, fs::path>>& overrides) {
    job.pixal = pixal;
    job.weights = root / "diffusion_models" /
                  (pixal ? "pixal3d_int8_convrot.safetensors" : "trellis_2_int8_convrot.safetensors");
    job.vae = root / "vae/trellis_2_shape_vae_bf16.safetensors";
    job.texture_vae = root / "vae/trellis_2_texture_vae_bf16.safetensors";
    job.vision = root / "clip_vision/dino_v3_L_naf_fp32.safetensors";
    job.foreground = root / "background_removal/birefnet.safetensors";
    job.camera = pixal ? root / "geometry_estimation/moge_2_vitl_normal_fp16.safetensors" : fs::path{};
    if (overrides.empty()) return;
    std::unordered_map<std::string, fs::path*> defaults;
    for (auto* file : {&job.weights, &job.vae, &job.texture_vae, &job.vision, &job.foreground, &job.camera})
        if (!file->empty()) defaults.emplace(file->filename().string(), file);
    for (const auto& [name, path] : overrides) {
        auto target = defaults.extract(name);
        if (target.empty()) throw std::invalid_argument("expected one override per model file");
        if (!path.is_absolute()) throw std::invalid_argument("weight override must be absolute");
        *target.mapped() = path;
    }
}

void validate_job(const Reconstruction& job, bool check_only) {
    if (job.resolution != 512 && job.resolution != 1024)
        throw std::invalid_argument("resolution must be 512 or 1024");
    if (job.texture != 1024 && job.texture != 2048 && job.texture != 4096)
        throw std::invalid_argument("texture must be 1024, 2048 or 4096");
    if (!(job.fill >= .5 && job.fill <= 1))
        throw std::invalid_argument("subject fill must be between 0.5 and 1");
    if (!job.faces) throw std::invalid_argument("triangle target must be positive");
    if (!check_only && job.output.empty()) throw std::invalid_argument("empty output path");
    if (!job.output.empty() && fs::exists(job.output)) throw std::invalid_argument("output already exists");
    if (!job.preview.empty() &&
        (job.preview.lexically_normal() == job.output.lexically_normal() || fs::exists(job.preview)))
        throw std::invalid_argument("preview requires a separate new path");
    if (!job.stages.empty() && (!job.reuse.empty() || fs::exists(job.stages)))
        throw std::invalid_argument("use a new directory for --stages without reuse");
    if (!job.image.empty() && !fs::is_regular_file(job.image))
        throw fs::filesystem_error("Cannot read image", job.image,
                                   std::make_error_code(std::errc::no_such_file_or_directory));
}

void probe_device(int index, pi3d_device_info& info) {
    int count = 0, previous = 0;
    check(cudaGetDeviceCount(&count));
    info = {};
    info.struct_size = sizeof(info);
    info.index = index;
    info.device_count = count;
    if (!count) throw CudaError("No CUDA devices");
    if (index < 0 || index >= count) throw std::invalid_argument("invalid CUDA device index");
    check(cudaGetDevice(&previous));
    struct Restore {
        int id;
        ~Restore() {
            if (id >= 0) cudaSetDevice(id);
        }
    } restore{previous == index ? -1 : previous};
    if (previous != index) check(cudaSetDevice(index));
    cudaDeviceProp device{};
    check(cudaGetDeviceProperties(&device, index));
    info.total_bytes = device.totalGlobalMem;
    info.major = device.major;
    info.minor = device.minor;
    std::copy_n(device.name, sizeof(info.name) - 1, info.name);
    // Enumeration alone doesn't prove that this build can execute kernels on the device.
    const float input = 0;
    {
        auto pixel = vision::upload({&input, 1}, 1, 1);
        vision::activate(pixel, vision::Activation::sigmoid);
        if (pixel.host()[0] != .5f) throw CudaError("CUDA kernel probe failed");
    }
    std::size_t free, total;
    check(cudaMemGetInfo(&free, &total));
    info.total_bytes = total;
    info.free_bytes = free;
}
} // namespace pi3d
