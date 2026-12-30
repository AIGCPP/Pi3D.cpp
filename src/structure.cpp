#include "structure.hpp"

#include "attention.hpp"
#include "model.hpp"
#include "ops.hpp"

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
constexpr int hidden = tokens * width, latent = tokens * channels, padded = tokens * 32;
constexpr std::size_t mib = 1u << 20;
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
    Slot state = floats(hidden), norm = floats(hidden), result = floats(hidden);
    Slot wide = floats(tokens * expansion), mod = floats(6 * width), local_mod = floats(6 * width);
    Slot shared, context, projection, scratch, layers;
    std::size_t stride;
    int slots;

    explicit Plan(const Model& model, std::size_t limit) {
        shared = reserve(model.shared.bytes);
        context = floats(model.context_tokens * feature_width);
        projection = floats(model.pixal ? tokens * feature_width : 0);
        scratch = reserve(std::max({attention_workspace(tokens), attention_workspace(model.context_tokens),
                                    linear_workspace(tokens, expansion)}));
        stride = model.layers.front().pack.bytes;
        if (bytes + stride > limit)
            throw std::runtime_error("structure inference needs at least " +
                                     std::to_string((bytes + stride + mib - 1) / mib) +
                                     " MiB of device arena");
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
    Blas blas;
    const Plan plan;
    std::unique_ptr<Bytes, FreeDevice> memory;
    std::unique_ptr<Bytes[]> staging;

    Bytes* ptr(Slot s) { return memory.get() + s.offset; }
    float* fp(Slot s) { return reinterpret_cast<float*>(ptr(s)); }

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

    void block(const Block& b, const Bytes* weights, bool positive) {
        auto* x = fp(plan.state);
        auto* h = fp(plan.norm);
        auto* a = fp(plan.result);
        auto* wide = fp(plan.wide);
        auto* m = fp(plan.local_mod);
        auto* temp = ptr(plan.scratch);
        auto linear = [&](const Linear& l, const float* in, float* out, int rows = tokens) {
            convrot_linear(blas.handle, rows, l.in, l.out, in, l.w.get<std::int8_t>(weights),
                           l.scale.get(weights), l.bias.get(weights), out, temp);
        };
        check(cudaMemcpyAsync(m, fp(plan.mod), 6 * width * sizeof(float), cudaMemcpyDeviceToDevice));
        add(6 * width, m, b.modulation.get(weights));
        normalize(tokens, width, x, h, 1e-6f, m, m + width, true);
        linear(b.qkv, h, wide);
        attention(blas.handle, wide, nullptr, tokens, b.self_q.get(weights), b.self_k.get(weights), a, temp);
        linear(b.self_out, a, h);
        add(hidden, x, h, m + 2 * width, width);

        normalize(tokens, width, x, h, 1e-6f, b.shift.get(weights), b.gain.get(weights));
        linear(b.q, h, wide);
        float* kv = wide + hidden;
        // Self-attention has finished with the third QKV plane. Keep negative features
        // disjoint from both the query and the packed key/value destination.
        auto* zeros = wide + 2 * hidden;
        if (!positive)
            check(cudaMemsetAsync(
                zeros, 0, (model.pixal ? tokens : model.context_tokens) * feature_width * sizeof(float)));
        linear(b.kv, positive ? fp(plan.context) : zeros, kv, model.context_tokens);
        attention(blas.handle, wide, kv, model.context_tokens, b.cross_q.get(weights), b.cross_k.get(weights),
                  a, temp);
        linear(b.cross_out, a, h);
        if (model.pixal) {
            linear(b.project, positive ? fp(plan.projection) : zeros, a);
            add(hidden, h, a);
        }
        add(hidden, x, h);
        normalize(tokens, width, x, h, 1e-6f, m + 3 * width, m + 4 * width, true);
        linear(b.up, h, wide);
        gelu(tokens * expansion, wide);
        linear(b.down, wide, h);
        add(hidden, x, h, m + 5 * width, width);
    }

  public:
    Flow(const Model& m, const Weights& features, std::size_t budget)
        : model(m), plan(m, available(budget)), memory(allocate(plan.bytes)),
          staging(std::make_unique_for_overwrite<Bytes[]>(std::max(m.shared.bytes, plan.stride))) {
        std::cerr << (m.pixal ? "Pixal3D" : "TRELLIS.2") << ": " << plan.slots << '/' << blocks
                  << " block slots, " << (plan.bytes + mib - 1) / mib << " MiB arena\n";
        auto load = [&](const char* name, Slot slot, std::size_t n) {
            std::span<float> data(reinterpret_cast<float*>(staging.get()), n * feature_width);
            input(features, name, {1, n, feature_width}, data);
            check(cudaMemcpy(ptr(slot), data.data(), data.size_bytes(), cudaMemcpyHostToDevice));
        };
        load("context", plan.context, m.context_tokens);
        if (m.pixal) load("projection", plan.projection, tokens);
        upload(m.shared, ptr(plan.shared));
        // Below the resident budget, the final slot streams the remaining blocks in order.
        const int resident = plan.slots == blocks ? blocks : plan.slots - 1;
        for (int i = 0; i < resident; ++i)
            upload(m.layers[i].pack, ptr(plan.layers) + i * plan.stride);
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
        check(cudaMemcpy(wide, noise.data(), latent * sizeof(float), cudaMemcpyHostToDevice));
        transpose(blas.handle, channels, tokens, wide, h);
        global(model.input, tokens, h, x);
        for (int i = 0; i < blocks; ++i) {
            const int slot = std::min(i, plan.slots - 1);
            auto* base = ptr(plan.layers) + slot * plan.stride;
            if (staging && slot == plan.slots - 1) upload(model.layers[i].pack, base);
            block(model.layers[i], base, positive);
        }
        normalize(tokens, width, x, h, 1e-5f);
        global(model.output, tokens, h, wide);
        transpose(blas.handle, tokens, channels, wide, h);
        check(cudaMemcpy(velocity.data(), h, velocity.size_bytes(), cudaMemcpyDeviceToHost));
        finite(velocity, "predicted velocity");
    }
};

float shifted(float t) {
    return 5.f * t / (1.f + 4.f * t);
}

float deviation(std::span<const float> values) {
    double sum = 0, squares = 0;
    for (double v : values)
        sum += v;
    const double mean = sum / values.size();
    for (double v : values)
        squares += (v - mean) * (v - mean);
    return static_cast<float>(std::sqrt(squares / (values.size() - 1)));
}

// Match the studio's shifted normal schedule, Euler, CFG override and x0 rescaling.
// The 24 padding channels have zero velocity but do contribute to both standard deviations.
void sample(Flow& flow, std::span<float> x, int steps) {
    std::vector<float> pos(padded), neg(latent), guided(padded);
    // The normal scheduler interpolates timesteps, not sigmas. Work in the
    // original 0..1000 units and anchor both endpoints like torch.linspace.
    const float end = 1000.f * shifted(.001f);
    const float delta = steps > 1 ? (end - 1000.f) / (steps - 1) : 0.f;
    auto sigma = [=](int i) {
        if (i == steps) return 0.f;
        if (i == 0) return 1.f;
        const float t = i < steps / 2 ? 1000.f + delta * i : end - delta * (steps - 1 - i);
        return shifted(t / 1000.f);
    };
    for (int i = 0; i < steps; ++i) {
        const float s = sigma(i), next = sigma(i + 1);
        flow.predict(x, s * 1000, true, std::span(pos).first(latent));
        for (int j = 0; j < latent; ++j)
            pos[j] = x[j] - s * pos[j];
        std::copy(x.begin() + latent, x.end(), pos.begin() + latent);
        if (s > shifted(1.f - .667f)) {
            flow.predict(x, s * 1000, false, neg);
            for (int j = 0; j < latent; ++j) {
                const float u = x[j] - s * neg[j];
                guided[j] = u + 7.5f * (pos[j] - u);
            }
            std::copy(x.begin() + latent, x.end(), guided.begin() + latent);
            const float ratio = deviation(pos) / std::max(1e-8f, deviation(guided));
            for (int j = 0; j < padded; ++j)
                pos[j] = .7f * (guided[j] * ratio) + .3f * guided[j];
        }
        for (int j = 0; j < padded; ++j) {
            // Match the residual returned by the CFG hook before the Euler step.
            const float denoised = x[j] - (x[j] - pos[j]);
            x[j] += ((x[j] - denoised) / s) * (next - s);
        }
        std::cerr << "structure " << i + 1 << '/' << steps << '\n';
    }
    finite(x, "sample");
}
} // namespace

void inspect(const std::filesystem::path& path) {
    const Model model(path);
    const Plan full(model, std::size_t(-1));
    std::cout << (model.pixal ? "Pixal3D" : "TRELLIS.2") << " structure: " << blocks
              << " blocks, INT8 ConvRot-256\n"
              << "arena bytes: streamed=" << full.layers.offset + full.stride << " resident=" << full.bytes
              << '\n';
}

void run(const Request& request) {
    if (std::filesystem::exists(request.output))
        throw std::runtime_error("output already exists: " + request.output.string());
    const Model model(request.weights);
    const Weights features(request.input);
    if (!model.pixal && features.contains("projection"))
        throw std::runtime_error("TRELLIS.2 does not use Pixal3D projection");
    std::vector<float> noise(padded);
    input(features, "noise", {1, 32, 16, 16, 16}, noise);
    Flow flow(model, features, request.budget);
    if (request.steps) {
        sample(flow, noise, request.steps);
        write_f32(request.output, "latent_tensor", {1, 32, 16, 16, 16}, noise);
    } else {
        std::vector<float> result(latent);
        flow.predict(noise, request.timestep, true, result);
        write_f32(request.output, "velocity", {1, channels, 16, 16, 16}, result);
    }
}
} // namespace pi3d
