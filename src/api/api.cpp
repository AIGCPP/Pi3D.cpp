// SPDX-License-Identifier: Apache-2.0
#include <pi3d/pi3d.h>

#include "pipeline/cascade.hpp"
#include "pipeline/image.hpp"
#include "kernels/ops.hpp"
#include "runtime/runtime.hpp"
#include "pipeline/structure.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cuda_runtime.h>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string_view>
#include <system_error>

struct pi3d_result {
    std::uint32_t seed;
    std::string report;
};

struct pi3d_engine {
    pi3d_engine(pi3d::Reconstruction job, int device)
        : config(std::move(job)), device(device), weights(config.weights) {}

    const pi3d::Reconstruction config;
    const int device;
    pi3d::Weights weights;
    std::mutex mutex;
    std::condition_variable idle;
    bool busy = false, closing = false;
    std::atomic<bool> stop{false};
};

namespace {
namespace fs = std::filesystem;
using nlohmann::json;
using pi3d::Reconstruction;
using pi3d::Weights;
using Clock = std::chrono::steady_clock;

static_assert(sizeof(pi3d_engine_params) == 56 && sizeof(pi3d_gen_params) == 88 &&
              sizeof(pi3d_progress) == 40 && sizeof(pi3d_device_info) == 296);

struct Status {
    pi3d_status value;
    const char* name;
    const char* code;
};
constexpr Status statuses[] = {
    {PI3D_OK, "PI3D_OK", "ok"},
    {PI3D_CANCELLED, "PI3D_CANCELLED", "cancelled"},
    {PI3D_ERR_INVALID_ARGUMENT, "PI3D_ERR_INVALID_ARGUMENT", "invalid_params"},
    {PI3D_ERR_ABI_MISMATCH, "PI3D_ERR_ABI_MISMATCH", "abi_mismatch"},
    {PI3D_ERR_NOT_SUPPORTED, "PI3D_ERR_NOT_SUPPORTED", "not_supported"},
    {PI3D_ERR_BUSY, "PI3D_ERR_BUSY", "busy"},
    {PI3D_ERR_OUT_OF_MEMORY, "PI3D_ERR_OUT_OF_MEMORY", "out_of_memory"},
    {PI3D_ERR_MODEL, "PI3D_ERR_MODEL", "model"},
    {PI3D_ERR_IO, "PI3D_ERR_IO", "io"},
    {PI3D_ERR_CUDA, "PI3D_ERR_CUDA", "cuda"},
    {PI3D_ERR_INTERNAL, "PI3D_ERR_INTERNAL", "internal"},
};

// Reporting an allocation failure must not itself allocate.
thread_local char last_error[8192];
struct Failure : std::runtime_error {
    pi3d_status status;
    Failure(pi3d_status status, const char* message) : std::runtime_error(message), status(status) {}
};

template <class Run, class Error> pi3d_status attempt(Run&& run, Error&& error) {
    try {
        run();
        return PI3D_OK;
    } catch (const pi3d::Cancelled&) {
        return PI3D_CANCELLED;
    } catch (const Failure& e) {
        return error(e.status, e.what());
    } catch (const std::invalid_argument& e) {
        return error(PI3D_ERR_INVALID_ARGUMENT, e.what());
    } catch (const std::bad_alloc& e) {
        return error(PI3D_ERR_OUT_OF_MEMORY, e.what());
    } catch (const pi3d::BudgetExceeded& e) {
        return error(PI3D_ERR_OUT_OF_MEMORY, e.what());
    } catch (const pi3d::CudaError& e) {
        return error(PI3D_ERR_CUDA, e.what());
    } catch (const std::system_error& e) {
        return error(PI3D_ERR_IO, e.what());
    } catch (const std::exception& e) {
        return error(PI3D_ERR_INTERNAL, e.what());
    } catch (...) {
        return error(PI3D_ERR_INTERNAL, "Unknown engine error");
    }
}

template <class Run> pi3d_status api(Run&& run) noexcept {
    // A callback can enter the API again; only a job inherits its own cancellation hooks.
    pi3d::Scope scope(pi3d::Control{});
    return attempt(run, [](pi3d_status status, const char* message) noexcept {
        std::snprintf(last_error, sizeof(last_error), "%s", message);
        return status;
    });
}

template <class T> void reset(T** out) {
    if (!out) throw std::invalid_argument("Missing output pointer");
    *out = nullptr;
}

template <class T> void check_size(const T* params, std::size_t size) {
    if (!params) throw std::invalid_argument("Missing parameter struct");
    if (size != sizeof(T)) throw Failure(PI3D_ERR_ABI_MISMATCH, "Unsupported struct_size");
}

template <class T> void check_size(const T* params) {
    check_size(params, params ? params->struct_size : 0);
}

void save(pi3d_result** out, const json& report, std::uint32_t seed = 0) {
    *out = new pi3d_result{seed, report.dump(-1, ' ', false, json::error_handler_t::replace)};
}

void request(Reconstruction& job, const pi3d_gen_params& params, bool check_only = false) {
    if (!params.image || !*params.image) throw std::invalid_argument("Missing image path");
    if ((!params.output && !check_only) || (params.output && !*params.output))
        throw std::invalid_argument("Missing output path");
    if ((params.preview_output && !*params.preview_output) || (params.stages && !*params.stages) ||
        (params.reuse && !*params.reuse))
        throw std::invalid_argument("preview_output, stages and reuse must be non-empty paths");
    job.image = params.image;
    if (params.output) job.output = params.output;
    if (params.preview_output) job.preview = params.preview_output;
    if (params.stages) job.stages = params.stages;
    if (params.reuse) job.reuse = params.reuse;
    job.fill = params.fill;
    job.seed = params.seed;
    job.resolution = static_cast<int>(params.resolution);
    job.texture = static_cast<int>(params.texture);
    job.faces = params.faces;
}

json settings(const Reconstruction& job, int device) {
    return {{"family", job.pixal ? "pixal" : "trellis"},
            {"mode", job.reuse.empty() ? "image" : "paint"},
            {"device", device},
            {"vram_budget_bytes", job.budget},
            {"resolution", job.resolution},
            {"texture", job.texture},
            {"faces", job.faces},
            {"fill", job.fill},
            {"seed_used", job.seed}};
}

// Match model roles by tensor content, not by filenames (overrides can rename any file).
struct Component {
    const char* kind;
    const char* marker;
    std::initializer_list<std::size_t> shape;
    const char* required;
    bool bf16 = false;
};
constexpr Component shape{
    "shape_vae", "shape_dec.from_latent.weight", {1024, 32}, "struct_dec.input_layer.weight", true};
constexpr Component texture{
    "texture_vae", "txt_dec.from_latent.weight", {1024, 32}, "txt_dec.output_layer.weight", true};
constexpr Component vision{
    "vision", "embeddings.patch_embeddings.weight", {1024, 3, 16, 16}, "embeddings.register_tokens"};
constexpr Component foreground{
    "foreground", "decoder.conv_out1.0.weight", {1, 240, 1, 1}, "decoder.decoder_block1.conv_in.weight"};
constexpr Component camera{"camera",
                           "encoder.backbone.patch_embed.proj.weight",
                           {1024, 3, 14, 14},
                           "points_head.output_blocks.4.weight"};

void validate_component(const Weights& file, const Component& part) {
    const auto& t = file.at(part.marker);
    if (!std::ranges::equal(t.shape, part.shape) ||
        (t.dtype != "BF16" && (part.bf16 || (t.dtype != "F16" && t.dtype != "F32"))))
        throw std::runtime_error(std::string("Unexpected tensor shape or dtype: ") + part.marker);
    file.at(part.required);
}

struct Diffusion {
    bool pixal;
    std::size_t structure_bytes;
};
Diffusion validate_diffusion(const Weights& file) {
    const pi3d::Model structure(file, pi3d::Stage::structure);
    for (auto stage : {pi3d::Stage::shape512, pi3d::Stage::shape1024, pi3d::Stage::texture})
        (void)pi3d::Model(file, stage);
    return {structure.pixal, pi3d::structure_min_bytes(structure)};
}

template <class Read> auto model_data(Read&& read) {
    try {
        return read();
    } catch (const std::system_error&) {
        throw;
    } catch (const json::exception& e) {
        throw Failure(PI3D_ERR_MODEL, e.what());
    } catch (const std::runtime_error& e) {
        throw Failure(PI3D_ERR_MODEL, e.what());
    }
}

json inspect(const fs::path& path) {
    const auto status = fs::status(path);
    if (!fs::exists(status)) throw Failure(PI3D_ERR_IO, "Model file does not exist");
    if (!fs::is_regular_file(status)) throw std::invalid_argument("Expected a regular file");
    json report{{"path", path.string()}, {"file_bytes", fs::file_size(path)},
                {"tensors", 0},          {"kind", "unknown"},
                {"loadable", false},     {"note", "Unrecognized model tensors"}};
    try {
        model_data([&] {
            const Weights file(path);
            report["tensors"] = file.tensor_count();
            report["data_bytes"] = file.data_bytes();
            if (file.contains("model.structure_model.input_layer.weight")) {
                report["kind"] = "diffusion";
                const auto flow = validate_diffusion(file);
                report["family"] = flow.pixal ? "pixal" : "trellis";
                report["quantization"] = "int8_convrot256";
                report["structure_min_bytes"] = flow.structure_bytes;
                report["loadable"] = true;
                report["note"] = "";
            } else {
                for (auto part : {&shape, &texture, &vision, &foreground, &camera}) {
                    if (!file.contains(part->marker)) continue;
                    report["kind"] = part->kind;
                    validate_component(file, *part);
                    report["loadable"] = true;
                    report["note"] = "Component identified by header; layers are checked during inference";
                    break;
                }
            }
        });
    } catch (const Failure& e) {
        report["note"] = e.what();
    }
    return report;
}

struct Plan {
    pi3d_device_info device{};
    std::size_t structure_bytes = 0;
};

std::unique_ptr<pi3d_engine> load(const pi3d_engine_params& params, Plan& plan) {
    if (params.reserved) throw std::invalid_argument("reserved must be zero");
    if (params.device < 0) throw std::invalid_argument("Invalid CUDA device index");
    const std::string_view family = params.family ? params.family : "";
    if (family != "trellis" && family != "pixal") throw std::invalid_argument("Expected trellis or pixal");
    if (!params.model || !*params.model) throw std::invalid_argument("Missing model directory");
    if (params.weight_count > 6 || (params.weight_count && !params.weights))
        throw std::invalid_argument("Invalid weight overrides");
    std::vector<std::pair<std::string, fs::path>> overrides;
    overrides.reserve(params.weight_count);
    for (std::size_t i = 0; i < params.weight_count; ++i) {
        const auto& w = params.weights[i];
        if (!w.name || !*w.name || !w.path || !*w.path)
            throw std::invalid_argument("Each weight needs a name and path");
        overrides.emplace_back(w.name, w.path);
    }
    Reconstruction job;
    pi3d::set_models(job, fs::absolute(params.model), family == "pixal", overrides);
    job.budget = params.vram_budget_bytes;
    auto engine = model_data([&] {
        for (const auto& [name, path] : overrides)
            if (!fs::is_regular_file(path)) throw std::runtime_error("Missing weight override: " + name);
        auto e = std::make_unique<pi3d_engine>(std::move(job), params.device);
        const auto& config = e->config;
        const auto flow = validate_diffusion(e->weights);
        if (flow.pixal != config.pixal) throw std::runtime_error("Diffusion model family mismatch");
        plan.structure_bytes = flow.structure_bytes;
        validate_component(Weights(config.vae), shape);
        validate_component(Weights(config.texture_vae), texture);
        const Weights dino(config.vision);
        validate_component(dino, vision);
        if (config.pixal) {
            dino.at("naf.image_encoder.rope.periods");
            validate_component(Weights(config.camera), camera);
        }
        if (fs::exists(config.foreground)) validate_component(Weights(config.foreground), foreground);
        return e;
    });
    pi3d::probe_device(params.device, plan.device);
    return engine;
}

json dry_run(const pi3d_engine_params& params, const pi3d_gen_params& gen) {
    json report;
    const char* stage = "load";
    attempt(
        [&] {
            Plan plan;
            const auto engine = load(params, plan);
            stage = "generate";
            auto job = engine->config;
            request(job, gen, true);
            pi3d::validate_job(job, true);
            auto details = settings(job, engine->device);
            bool opaque;
            try {
                if (!job.reuse.empty()) pi3d::validate_reuse(job);
                const auto image = pi3d::load_image(job.image);
                details["image_width"] = image.width;
                details["image_height"] = image.height;
                opaque = image.alpha.empty();
            } catch (const json::exception& e) {
                throw std::invalid_argument(e.what());
            } catch (const std::system_error&) {
                throw;
            } catch (const std::runtime_error& e) {
                throw std::invalid_argument(e.what());
            }
            if (opaque && !fs::is_regular_file(job.foreground))
                throw Failure(PI3D_ERR_MODEL, "Opaque input requires BiRefNet foreground weights");
            // Same device headroom as Flow. Sparse passes depend on the generated geometry.
            const auto free = plan.device.free_bytes;
            const auto usable = free - std::min<std::uint64_t>(free, 256u << 20);
            const auto budget = job.budget ? std::min<std::uint64_t>(usable, job.budget) : usable;
            if (job.reuse.empty() && budget < plan.structure_bytes)
                throw Failure(PI3D_ERR_OUT_OF_MEMORY, "Insufficient device memory for the structure flow");
            details["foreground"] = opaque;
            details["available_bytes"] = budget;
            details["structure_min_bytes"] = job.reuse.empty() ? plan.structure_bytes : 0;
            report = {{"ok", true},
                      {"planned", true},
                      {"plan", std::move(details)},
                      {"refused_by", nullptr},
                      {"error", nullptr},
                      {"notes", {"Sparse and decoder memory use depends on the occupied cells"}}};
        },
        [&](pi3d_status status, const char* message) {
            const char* code = "internal";
            for (const auto& entry : statuses)
                if (entry.value == status) code = entry.code;
            report = {{"ok", false},
                      {"planned", false},
                      {"plan", nullptr},
                      {"refused_by", stage},
                      {"error", {{"code", code}, {"message", message}}}};
            return status;
        });
    return report;
}

class Device {
    int previous;
    bool changed;

  public:
    explicit Device(int index) {
        pi3d::check(cudaGetDevice(&previous));
        changed = previous != index;
        if (changed) pi3d::check(cudaSetDevice(index));
    }
    ~Device() {
        if (changed) cudaSetDevice(previous);
    }
};

// The mutex covers admission and retirement, never user callbacks or inference. A cancel can
// neither be lost to initialization of the current job nor leak into the next one.
class Job {
    pi3d_engine* engine;
    pi3d_result** result;
    pi3d_progress_fn callback = nullptr;
    void* user = nullptr;
    const Clock::time_point start = Clock::now();
    double elapsed() const { return std::chrono::duration<double>(Clock::now() - start).count(); }
    static bool stopped(void* state) { return static_cast<Job*>(state)->engine->stop.load(); }
    static bool progress(void* state, const char* phase, int step, int total, double fraction) {
        const auto& job = *static_cast<Job*>(state);
        const pi3d_progress p{sizeof(p), phase, step, total, fraction, job.elapsed()};
        return job.callback(&p, job.user) != 0;
    }

  public:
    Job(pi3d_engine* engine, pi3d_result** result) : engine(engine), result(result) {
        reset(result);
        if (!engine) throw std::invalid_argument("Missing engine");
        std::lock_guard lock(engine->mutex);
        if (engine->busy || engine->closing) throw Failure(PI3D_ERR_BUSY, "Engine is busy");
        engine->stop = false;
        engine->busy = true;
    }
    Job(const Job&) = delete;
    ~Job() {
        std::lock_guard lock(engine->mutex);
        engine->busy = false;
        engine->idle.notify_one();
    }

    template <class Run> void run(json report, Run&& operation, const pi3d_gen_params* gen = nullptr) {
        const auto seed = gen ? gen->seed : 0;
        if (gen) {
            callback = gen->progress;
            user = gen->user;
        }
        pi3d::Scope scope({this, stopped, callback ? progress : nullptr});
        bool cancelled = false;
        try {
            pi3d::checkpoint();
            operation();
        } catch (const pi3d::Cancelled&) {
            cancelled = true;
        }
        report["cancelled"] = cancelled;
        report["seconds"] = elapsed();
        report["host_copy_bytes"] = engine->weights.cached();
        if (!gen) report["vram_released_bytes"] = 0;
        save(result, report, seed);
        if (cancelled) throw pi3d::Cancelled{};
    }
};
} // namespace

extern "C" {
const char* pi3d_version() {
#define PI3D_STRING_VALUE(x) #x
#define PI3D_STRING(x) PI3D_STRING_VALUE(x)
    return PI3D_STRING(PI3D_VERSION_MAJOR) "." PI3D_STRING(PI3D_VERSION_MINOR) "." PI3D_STRING(
        PI3D_VERSION_PATCH);
#undef PI3D_STRING
#undef PI3D_STRING_VALUE
}

int32_t pi3d_abi_version() {
    return PI3D_ABI_VERSION;
}

const char* pi3d_status_string(pi3d_status status) {
    for (const auto& entry : statuses)
        if (entry.value == status) return entry.name;
    return "PI3D_UNKNOWN_STATUS";
}

const char* pi3d_last_error_message() {
    return last_error;
}

pi3d_status pi3d_probe_device(int32_t index, pi3d_device_info* info) {
    return api([&] {
        check_size(info);
        *info = {};
        info->struct_size = sizeof(*info);
        if (index < 0) throw std::invalid_argument("Invalid CUDA device index");
        pi3d::probe_device(index, *info);
    });
}

pi3d_status pi3d_engine_params_init(pi3d_engine_params* params, size_t size) {
    return api([&] {
        check_size(params, size);
        *params = {};
        params->struct_size = size;
    });
}

pi3d_status pi3d_gen_params_init(pi3d_gen_params* params, size_t size) {
    return api([&] {
        check_size(params, size);
        const Reconstruction defaults;
        *params = {};
        params->struct_size = size;
        params->fill = defaults.fill;
        params->seed = defaults.seed;
        params->resolution = defaults.resolution;
        params->texture = defaults.texture;
        params->faces = static_cast<uint32_t>(defaults.faces);
    });
}

pi3d_status pi3d_gen_params_validate(const pi3d_gen_params* params) {
    return api([&] {
        check_size(params);
        Reconstruction job;
        request(job, *params);
        pi3d::validate_job(job, false);
    });
}

pi3d_status pi3d_inspect_file(const char* path, pi3d_result** result) {
    return api([&] {
        reset(result);
        if (!path || !*path) throw std::invalid_argument("Missing model file path");
        save(result, inspect(path));
    });
}

pi3d_status pi3d_check(const pi3d_engine_params* engine, const pi3d_gen_params* gen, pi3d_result** result) {
    return api([&] {
        reset(result);
        check_size(engine);
        check_size(gen);
        save(result, dry_run(*engine, *gen), gen->seed);
    });
}

pi3d_status pi3d_engine_create(const pi3d_engine_params* params, pi3d_engine** engine) {
    return api([&] {
        reset(engine);
        check_size(params);
        Plan plan;
        *engine = load(*params, plan).release();
    });
}

pi3d_status pi3d_engine_preload(pi3d_engine* engine, uint64_t host_budget_bytes, pi3d_result** result) {
    return api([&] {
        Job job(engine, result);
        job.run({{"host_budget_bytes", host_budget_bytes}},
                [&] { engine->weights.preload(host_budget_bytes); });
    });
}

pi3d_status pi3d_generate(pi3d_engine* engine, const pi3d_gen_params* params, pi3d_result** result) {
    return api([&] {
        Job job(engine, result);
        check_size(params);
        auto config = engine->config;
        request(config, *params);
        auto report = settings(config, engine->device);
        report["output"] = config.output.string();
        if (!config.preview.empty()) report["preview_output"] = config.preview.string();
        job.run(
            std::move(report),
            [&] {
                const Device device(engine->device);
                pi3d::reconstruct(config, &engine->weights);
            },
            params);
    });
}

pi3d_status pi3d_engine_release(pi3d_engine* engine, int32_t keep_host_copy, pi3d_result** result) {
    return api([&] {
        Job job(engine, result);
        if (keep_host_copy != 0 && keep_host_copy != 1)
            throw std::invalid_argument("keep_host_copy must be 0 or 1");
        job.run({{"keep_host_copy", keep_host_copy != 0},
                 {"note", "No persistent device buffers; the CUDA context is unchanged"}},
                [&] {
                    if (!keep_host_copy) engine->weights.release();
                });
    });
}

pi3d_status pi3d_cancel(pi3d_engine* engine) {
    return api([&] {
        if (!engine) throw std::invalid_argument("Missing engine");
        std::lock_guard lock(engine->mutex);
        if (!engine->busy) throw Failure(PI3D_ERR_BUSY, "No active job");
        engine->stop = true;
    });
}

void pi3d_engine_free(pi3d_engine* engine) {
    if (!engine) return;
    api([&] {
        {
            std::unique_lock lock(engine->mutex);
            engine->closing = true;
            engine->stop = true;
            engine->idle.wait(lock, [&] { return !engine->busy; });
        }
        delete engine;
    });
}

uint32_t pi3d_result_seed(const pi3d_result* result) {
    return result ? result->seed : 0;
}
const char* pi3d_result_report_json(const pi3d_result* result) {
    return result ? result->report.c_str() : nullptr;
}
void pi3d_result_free(pi3d_result* result) {
    delete result;
}
} // extern "C"
