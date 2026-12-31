#include "structure.hpp"
#include "runtime/runtime.hpp"

#include "kernels/attention.hpp"
#include "models/model.hpp"
#include "kernels/ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cuda_runtime.h>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace pi3d {
namespace {
constexpr int structure_size = structure_tokens * 32;
constexpr std::size_t mib = 1u << 20;
constexpr std::size_t blas_workspace = 4 * mib;
using Bytes = std::byte;

// Buffer aliases reflect execution order: QKV and the expanded MLP never coexist.
// The same layout is used for preflight and execution, including BF16 expansion.
struct Plan {
    std::size_t bytes = 0;
    Slot reserve(std::size_t count) {
        Slot s{bytes};
        bytes += (count + 255) & ~std::size_t(255);
        return s;
    }
    Slot floats(std::size_t count) { return reserve(count * sizeof(float)); }
    Slot state, norm, result, wide, mod, local_mod;
    Slot shared, context, projection, xyz, texture_input, scratch, workspace, layers;
    std::size_t stride;
    int slots;

    Plan(const Model& model, int rows, std::size_t limit) {
        const auto n = static_cast<std::size_t>(rows);
        const auto l = static_cast<std::size_t>(model.context_tokens);
        state = floats(n * width);
        result = floats(n * width);
        mod = floats(6 * width);
        local_mod = floats(6 * width);
        shared = reserve(model.shared.bytes);
        context = reserve(linear_workspace(model.context_tokens, feature_width));
        projection = reserve(model.pixal ? linear_workspace(rows, model.projection_width) : 0);
        xyz = reserve(model.stage == Stage::structure ? 0 : n * sizeof(Cell));
        texture_input = floats(model.stage == Stage::texture ? n * model.input.in : 0);
        // Keep these contiguous: once QKV has been projected, the unused MLP tail,
        // normalization buffer and linear scratch are all idle until the output projection.
        const auto zeros = std::max(l * feature_width, model.pixal ? n * model.projection_width : 0);
        wide = floats(std::max(n * expansion, (n + 2 * l) * width + zeros));
        norm = floats(n * width);
        scratch = reserve(std::max(
            {attention_workspace(rows, rows), attention_workspace(rows, model.context_tokens),
             linear_workspace(rows, expansion), linear_workspace(model.context_tokens, feature_width)}));
        // A single stream reuses this aligned region across the entire sampling pass.
        // Keep cuBLAS work memory inside the budget instead of borrowing from its shared pool.
        workspace = reserve(blas_workspace);
        stride = model.layers.front().pack.bytes;
        if (bytes + stride > limit)
            throw BudgetExceeded("flow inference needs at least " +
                                 std::to_string((bytes + stride + mib - 1) / mib) + " MiB of device arena");
        slots = static_cast<int>(std::min<std::size_t>(blocks, (limit - bytes) / stride));
        layers = reserve(slots * stride);
    }
};

struct Blas {
    cublasHandle_t handle{};
    Blas() { check(cublasCreate(&handle)); }
    ~Blas() { cublasDestroy(handle); }
    Blas(const Blas&) = delete;
};

std::size_t available(std::size_t requested) {
    std::size_t free = 0, total = 0;
    check(cudaMemGetInfo(&free, &total));
    // Leave room for library scratch and changes in desktop usage.
    const std::size_t usable = free - std::min(free, 256 * mib);
    return requested ? std::min(usable, requested) : usable;
}

struct FreeDevice {
    void operator()(Bytes* p) const { cudaFree(p); }
};
std::unique_ptr<Bytes, FreeDevice> allocate(std::size_t size) {
    Bytes* p = nullptr;
    check(cudaMalloc(&p, size));
    return std::unique_ptr<Bytes, FreeDevice>(p);
}

void finite(std::span<const float> values, const std::string& name) {
    if (!std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("non-finite " + name);
}

void input(const Weights& file, const std::string& name, const std::vector<std::size_t>& shape,
           std::span<float> data) {
    const Tensor& tensor = file.at(name);
    if (tensor.dtype != "F32" || tensor.shape != shape)
        throw std::runtime_error("wrong input shape or dtype: " + name);
    file.read(tensor, data.data(), data.size_bytes());
    finite(data, name);
}

class Flow {
    const Model& model;
    const int tokens;
    Blas blas;
    const Plan plan;
    std::unique_ptr<Bytes, FreeDevice> memory;
    std::unique_ptr<Bytes[]> staging;
    QuantizedRows context{}, projection{};
    // Index by layer, never by the device slot that may stream several different layers.
    std::array<std::vector<float>, blocks> unconditional;
    bool captured = false;

    Bytes* ptr(Slot s) { return memory.get() + s.offset; }
    float* fp(Slot s) { return reinterpret_cast<float*>(ptr(s)); }
    std::span<float> scores_from(Slot s) {
        return {fp(s), (plan.workspace.offset - s.offset) / sizeof(float)};
    }

    void upload(const Pack& pack, Bytes* destination) {
        for (const auto& [tensor, slot] : pack.entries) {
            auto* p = staging.get() + slot.offset;
            model.file.read(*tensor, p, tensor->bytes);
            if (tensor->dtype == "BF16") {
                // Expand backwards so the packed data and device representation share staging.
                for (std::size_t i = tensor->bytes / 2; i-- > 0;) {
                    std::uint16_t high;
                    std::memcpy(&high, p + 2 * i, 2);
                    const std::uint32_t bits = std::uint32_t(high) << 16;
                    std::memcpy(p + 4 * i, &bits, 4);
                }
            }
        }
        check(cudaMemcpy(destination, staging.get(), pack.bytes, cudaMemcpyHostToDevice));
    }

    void global(const Linear& l, int rows, const float* x, float* y, bool silu = false) {
        const auto* base = ptr(plan.shared);
        dense(blas.handle, rows, l.in, l.out, x, l.w.get(base), l.bias.get(base), y, silu);
    }

    void block(int index, const Bytes* weights, bool positive) {
        const auto& b = model.layers[index];
        auto* x = fp(plan.state);
        auto* h = fp(plan.norm);
        auto* a = fp(plan.result);
        auto* wide = fp(plan.wide);
        auto* m = fp(plan.local_mod);
        auto temp = scores_from(plan.scratch);
        const int hidden = tokens * width;
        const auto* xyz = model.stage == Stage::structure ? nullptr : plan.xyz.get<int>(memory.get());
        auto project = [&](const Linear& l, QuantizedRows in, float* out) {
            convrot_linear(blas.handle, in, l.out, l.w.get<std::int8_t>(weights), l.scale.get(weights),
                           l.bias.get(weights), out);
        };
        auto linear = [&](const Linear& l, const float* in, float* out) {
            project(l, convrot_quantize(tokens, l.in, in, temp.data()), out);
        };
        check(cudaMemcpyAsync(m, fp(plan.mod), 6 * width * sizeof(float), cudaMemcpyDeviceToDevice));
        add(6 * width, m, b.modulation.get(weights));
        normalize(tokens, width, x, h, 1e-6f, m, m + width, true);
        linear(b.qkv, h, wide);
        attention(blas.handle, wide, nullptr, tokens, tokens, xyz, b.self_q.get(weights),
                  b.self_k.get(weights), a, scores_from(plan.wide).subspan(3 * hidden));
        linear(b.self_out, a, h);
        add(hidden, x, h, m + 2 * width, width);

        auto& row = unconditional[index];
        if (!positive && !row.empty()) {
            check(cudaMemcpyAsync(h, row.data(), width * sizeof(float), cudaMemcpyHostToDevice));
            add_bias(tokens, width, x, h);
        } else {
            normalize(tokens, width, x, h, 1e-6f, b.shift.get(weights), b.gain.get(weights));
            linear(b.q, h, wide);
            float* kv = wide + hidden;
            // Cross attention can have more image tokens than occupied voxels.
            auto* zeros = kv + 2 * model.context_tokens * width;
            if (!positive) {
                const int count = std::max(model.context_tokens * feature_width,
                                           model.pixal ? tokens * model.projection_width : 0);
                check(cudaMemsetAsync(zeros, 0, count * sizeof(float)));
            }
            project(b.kv,
                    positive ? context : convrot_quantize(model.context_tokens, b.kv.in, zeros, temp.data()),
                    kv);
            // The negative Pixal projection still needs its zero input after attention.
            auto scores =
                positive ? scores_from(plan.wide).subspan(hidden + 2 * model.context_tokens * width) : temp;
            attention(blas.handle, wide, kv, tokens, model.context_tokens, nullptr, b.cross_q.get(weights),
                      b.cross_k.get(weights), a, scores);
            linear(b.cross_out, a, h);
            if (model.pixal) {
                project(b.project,
                        positive ? projection : convrot_quantize(tokens, b.project.in, zeros, temp.data()),
                        a);
                add(hidden, h, a);
            }
            // Zero context gives identical keys, so the softmax is independent of Q.
            // Capture the actual projected result: a short final GEMM can round differently.
            if (!positive && !captured) row = uniform_row(tokens, width, h, temp.data());
            add(hidden, x, h);
        }
        normalize(tokens, width, x, h, 1e-6f, m + 3 * width, m + 4 * width, true);
        // Keep the input scales in the idle attention result while the expansion writes packed rows.
        const auto in = convrot_quantize(tokens, b.up.in, h, a);
        const auto expanded = convrot_gelu(blas.handle, in, b.up.out, b.up.w.get<std::int8_t>(weights),
                                           b.up.scale.get(weights), b.up.bias.get(weights), wide, temp.data());
        project(b.down, expanded, h);
        add(hidden, x, h, m + 5 * width, width);
    }

  public:
    Flow(const Model& m, const Condition& features, std::size_t budget, std::span<const Cell> cells = {},
         std::span<const float> shape = {})
        : model(m), tokens(m.stage == Stage::structure ? structure_tokens : static_cast<int>(cells.size())),
          plan(m, tokens, available(budget)), memory(allocate(plan.bytes)),
          staging(std::make_unique_for_overwrite<Bytes[]>(std::max(m.shared.bytes, plan.stride))) {
        check(cublasSetWorkspace(blas.handle, ptr(plan.workspace), blas_workspace));
        std::cerr << (m.pixal ? "Pixal3D" : "TRELLIS.2") << ": " << plan.slots << '/' << blocks
                  << " block slots, " << (plan.bytes + mib - 1) / mib << " MiB arena\n";
        // Every layer projects the same input with its own weights. Keep only the exact
        // INT8 rows and FP32 scales; the idle MLP buffer stages each upload in turn.
        auto load = [&](Slot slot, std::span<const float> data, int rows, int inputs, const char* name) {
            if (data.size() != std::size_t(rows) * inputs)
                throw std::runtime_error(std::string("wrong input size: ") + name);
            finite(data, name);
            check(cudaMemcpy(ptr(plan.wide), data.data(), data.size_bytes(), cudaMemcpyHostToDevice));
            return convrot_quantize(rows, inputs, fp(plan.wide), ptr(slot));
        };
        context = load(plan.context, features.context, m.context_tokens, feature_width, "context");
        if (m.pixal)
            projection = load(plan.projection, features.projection, tokens, m.projection_width, "projection");
        if (!cells.empty()) {
            static_assert(sizeof(Cell) == 3 * sizeof(int));
            check(cudaMemcpy(ptr(plan.xyz), cells.data(), cells.size_bytes(), cudaMemcpyHostToDevice));
        }
        if (m.stage == Stage::texture) {
            // Channel-major: retain the normalized shape half unchanged across all texture steps.
            const int n = tokens * m.channels;
            if (shape.size() != std::size_t(n))
                throw std::runtime_error("texture input requires a matching shape");
            finite(shape, "shape");
            check(cudaMemcpy(fp(plan.texture_input) + n, shape.data(), shape.size_bytes(),
                             cudaMemcpyHostToDevice));
        }
        upload(m.shared, ptr(plan.shared));
        // Below the resident budget, the final slot streams the remaining blocks in order.
        const int resident = plan.slots == blocks ? blocks : plan.slots - 1;
        for (int i = 0; i < resident; ++i) {
            checkpoint();
            upload(m.layers[i].pack, ptr(plan.layers) + i * plan.stride);
        }
        if (resident == blocks) staging.reset();
    }

    void predict(std::span<const float> noise, float timestep, bool positive, std::span<float> velocity) {
        auto* wide = fp(plan.wide);
        auto* h = fp(plan.norm);
        auto* x = fp(plan.state);
        std::array<float, 256> freq;
        for (int i = 0; i < 128; ++i) {
            const float phase = timestep * std::exp(-std::log(10000.f) * i / 128);
            freq[i] = std::cos(phase);
            freq[i + 128] = std::sin(phase);
        }
        check(cudaMemcpy(wide, freq.data(), sizeof(freq), cudaMemcpyHostToDevice));
        global(model.time_in, 1, wide, h, true);
        global(model.time_out, 1, h, wide, true);
        global(model.modulate, 1, wide, fp(plan.mod));
        auto* packed = model.stage == Stage::texture ? fp(plan.texture_input) : wide;
        check(cudaMemcpy(packed, noise.data(), tokens * model.channels * sizeof(float),
                         cudaMemcpyHostToDevice));
        transpose(blas.handle, model.input.in, tokens, packed, h);
        global(model.input, tokens, h, x);
        for (int i = 0; i < blocks; ++i) {
            checkpoint();
            const int slot = std::min(i, plan.slots - 1);
            auto* base = ptr(plan.layers) + slot * plan.stride;
            if (staging && slot == plan.slots - 1) upload(model.layers[i].pack, base);
            block(i, base, positive);
        }
        if (!positive) captured = true;
        normalize(tokens, width, x, h, 1e-5f);
        global(model.output, tokens, h, wide);
        transpose(blas.handle, tokens, model.channels, wide, h);
        check(cudaMemcpy(velocity.data(), h, velocity.size_bytes(), cudaMemcpyDeviceToHost));
        finite(velocity, "predicted velocity");
    }
};

float deviation(std::span<const float> values) {
    double sum = 0, squares = 0;
    for (double v : values)
        sum += v;
    const double mean = sum / values.size();
    for (double v : values)
        squares += (v - mean) * (v - mean);
    return static_cast<float>(std::sqrt(squares / (values.size() - 1)));
}

// Only the dense structure model has 24 padding channels. They still affect CFG's deviations.
void sample(Flow& flow, std::span<float> x, int steps, Stage stage) {
    const bool structure = stage == Stage::structure;
    const int padded = static_cast<int>(x.size());
    const int latent = structure ? structure_tokens * 8 : padded;
    const float shift = structure ? 5.f : 3.f;
    const float rescale = structure ? .7f : .5f;
    const auto shifted = [shift](float t) { return shift * t / (1.f + (shift - 1.f) * t); };
    const bool cfg = stage != Stage::texture;
    std::vector<float> pos(padded), neg(cfg ? latent : 0), guided(cfg ? padded : 0);
    // The normal scheduler interpolates timesteps, not sigmas. Work in the
    // original 0..1000 units and anchor both endpoints like torch.linspace.
    const float end = 1000.f * shifted(.001f);
    const float delta = steps > 1 ? (end - 1000.f) / (steps - 1) : 0.f;
    auto sigma = [=](int i) {
        if (i == steps) return 0.f;
        if (i == 0) return 1.f;
        // The 1024 refinement uses the simple scheduler, indexing the discrete table backwards.
        if (stage == Stage::shape1024) return shifted((1000 - i * 1000 / steps) / 1000.f);
        const float t = i < steps / 2 ? 1000.f + delta * i : end - delta * (steps - 1 - i);
        return shifted(t / 1000.f);
    };
    const auto phase = structure                   ? "structure"
                       : stage == Stage::shape512  ? "shape_512"
                       : stage == Stage::shape1024 ? "shape_1024"
                                                   : "texture";
    const double start = structure                   ? .04
                         : stage == Stage::shape512  ? .15
                         : stage == Stage::shape1024 ? .3
                                                     : .70;
    const double end_fraction = structure                   ? .15
                                : stage == Stage::shape512  ? .3
                                : stage == Stage::shape1024 ? .66
                                                            : .9;
    progress(phase, 0, steps, start);
    for (int i = 0; i < steps; ++i) {
        const float s = sigma(i), next = sigma(i + 1);
        flow.predict(x, s * 1000, true, std::span(pos).first(latent));
        for (int j = 0; j < latent; ++j)
            pos[j] = x[j] - s * pos[j];
        std::copy(x.begin() + latent, x.end(), pos.begin() + latent);
        if (cfg && s > shifted(1.f - (structure ? .667f : .769f))) {
            flow.predict(x, s * 1000, false, neg);
            for (int j = 0; j < latent; ++j) {
                const float u = x[j] - s * neg[j];
                guided[j] = u + 7.5f * (pos[j] - u);
            }
            std::copy(x.begin() + latent, x.end(), guided.begin() + latent);
            const float ratio = deviation(pos) / std::max(1e-8f, deviation(guided));
            for (int j = 0; j < padded; ++j)
                pos[j] = rescale * (guided[j] * ratio) + (1.f - rescale) * guided[j];
        }
        for (int j = 0; j < padded; ++j) {
            // Match the residual returned by the CFG hook before the Euler step.
            const float denoised = x[j] - (x[j] - pos[j]);
            x[j] += ((x[j] - denoised) / s) * (next - s);
        }
        const auto label = structure                  ? "structure"
                           : stage == Stage::shape512 ? "shape 512"
                           : stage == Stage::texture  ? "texture"
                                                      : "shape 1024";
        std::cerr << label << ' ' << i + 1 << '/' << steps << '\n';
        progress(phase, i + 1, steps, start + (end_fraction - start) * (i + 1) / steps);
    }
    finite(x, "sample");
}
} // namespace

std::size_t structure_min_bytes(const Model& model) {
    const Plan plan(model, structure_tokens, std::size_t(-1));
    return plan.layers.offset + plan.stride;
}

void inspect(const std::filesystem::path& path) {
    const Weights weights(path);
    const Model model(weights, Stage::structure);
    const Plan full(model, structure_tokens, std::size_t(-1));
    std::cout << (model.pixal ? "Pixal3D" : "TRELLIS.2") << " structure: " << blocks
              << " blocks, INT8 ConvRot-256\n"
              << "arena bytes: streamed=" << full.layers.offset + full.stride << " resident=" << full.bytes
              << '\n';
}

std::vector<float> read_context(const Model& model, const Weights& features) {
    const auto n = std::size_t(model.context_tokens);
    std::vector<float> context(n * feature_width);
    input(features, "context", {1, n, feature_width}, context);
    return context;
}

static Condition structure_condition(const Model& model, const Weights& features) {
    Condition condition{read_context(model, features), {}};
    if (model.pixal) {
        condition.projection.resize(structure_tokens * feature_width);
        input(features, "projection", {1, structure_tokens, feature_width}, condition.projection);
    } else if (features.contains("projection")) {
        throw std::runtime_error("TRELLIS.2 does not use Pixal3D projection");
    }
    return condition;
}

std::vector<float> sample_structure(const Model& model, const Weights& features, int steps,
                                    std::size_t budget) {
    std::vector<float> noise(structure_size);
    input(features, "noise", {1, 32, 16, 16, 16}, noise);
    if (steps) {
        Flow flow(model, structure_condition(model, features), budget);
        sample(flow, noise, steps, Stage::structure);
    }
    return noise;
}

void sample_stage(const Model& model, const Condition& condition, std::span<const Cell> cells,
                  std::span<float> noise, std::size_t budget, std::span<const float> shape) {
    if (model.stage == Stage::structure) {
        if (!cells.empty() || noise.size() != structure_size)
            throw std::runtime_error("expected a 32x16x16x16 structure input");
    } else if (cells.empty() || cells.size() > 65536 || noise.size() != cells.size() * 32) {
        throw std::runtime_error("sparse flow requires 1..65536 occupied cells and 32 noise channels");
    }
    Flow flow(model, condition, budget, cells, shape);
    sample(flow, noise, model.stage == Stage::shape512 ? 20 : 12, model.stage);
}

void run(const Request& request) {
    if (std::filesystem::exists(request.output))
        throw std::runtime_error("output already exists: " + request.output.string());
    const Weights weights(request.weights), features(request.input);
    const Model model(weights, Stage::structure);
    auto noise = sample_structure(model, features, request.steps, request.budget);
    if (request.steps) {
        write_f32(request.output, "latent_tensor", {1, 32, 16, 16, 16}, noise);
    } else {
        Flow flow(model, structure_condition(model, features), request.budget);
        std::vector<float> result(structure_tokens * 8);
        flow.predict(noise, request.timestep, true, result);
        write_f32(request.output, "velocity", {1, 8, 16, 16, 16}, result);
    }
}
} // namespace pi3d
