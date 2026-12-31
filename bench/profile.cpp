// Linux: profile attention TOKENS uses compact scratch; append arena to include the idle MLP buffers.
// See bench/README.md for the pi3d_profile build and measurement procedure.
#include "kernels/attention.hpp"
#include "models/decoder.hpp"
#include "models/model.hpp"
#include "kernels/ops.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cuda_runtime.h>
#include <iostream>
#include <map>
#include <stdexcept>

namespace {
// Only allocations made by the linked engine, not the CUDA context or internal cuBLAS buffers.
std::map<void*, std::size_t> allocations;
std::size_t live = 0, peak = 0;
} // namespace
extern "C" cudaError_t __real_cudaMalloc(void**, std::size_t);
extern "C" cudaError_t __real_cudaFree(void*);
extern "C" cudaError_t __wrap_cudaMalloc(void** p, std::size_t bytes) {
    auto status = __real_cudaMalloc(p, bytes);
    if (status == cudaSuccess) {
        allocations.emplace(*p, bytes);
        live += bytes;
        peak = std::max(peak, live);
    }
    return status;
}
extern "C" cudaError_t __wrap_cudaFree(void* p) {
    auto status = __real_cudaFree(p);
    if (p && status == cudaSuccess) {
        auto allocation = allocations.extract(p);
        if (!allocation.empty()) live -= allocation.mapped();
    }
    return status;
}

namespace {
using namespace pi3d;
using Clock = std::chrono::steady_clock;

void bench_attention(int n, bool arena) {
    const auto compact = attention_workspace(n, n);
    const auto scratch = arena ? std::size_t(n) * (expansion - 2 * width) * sizeof(float) +
                                     std::max(compact, linear_workspace(n, expansion))
                               : compact;
    cublasHandle_t handle;
    check(cublasCreate(&handle));
    float *q, *out, *scores, *gain;
    int* xyz;
    check(cudaMalloc(&q, std::size_t(n) * 3 * width * sizeof(float)));
    check(cudaMalloc(&out, std::size_t(n) * width * sizeof(float)));
    check(cudaMalloc(&scores, scratch));
    check(cudaMalloc(&gain, width * sizeof(float)));
    check(cudaMalloc(&xyz, n * 3 * sizeof(int)));
    check(cudaMemset(xyz, 0, n * 3 * sizeof(int)));
    check(cudaMemset(gain, 0x3f, width * sizeof(float)));
    std::vector<float> data(n * 3 * width);
    unsigned state = 13;
    for (auto& x : data) {
        state = 1664525u * state + 1013904223u;
        x = float(int(state)) * 0x1p-31f;
    }
    check(cudaMemcpy(q, data.data(), data.size() * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<double> times;
    for (int i = 0; i < 8; i++) {
        const auto start = Clock::now();
        attention(handle, q, nullptr, n, n, xyz, gain, gain, out, {scores, scratch / sizeof(float)});
        check(cudaDeviceSynchronize());
        if (i >= 3) times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
    }
    std::sort(times.begin(), times.end());
    std::cout << "tokens=" << n << " median_ms=" << times[2] << " scratch_bytes=" << scratch
              << " peak_bytes=" << peak << '\n';
    for (void* p : {static_cast<void*>(q), static_cast<void*>(out), static_cast<void*>(scores),
                    static_cast<void*>(gain), static_cast<void*>(xyz)})
        check(cudaFree(p));
    check(cublasDestroy(handle));
}

void bench_shape(const std::filesystem::path& vae, const std::filesystem::path& stages) {
    const Weights weights(vae), xyz(stages / "1024-cells.safetensors"),
        latent(stages / "1024-slat.safetensors");
    const auto& positions = xyz.at("cells");
    const auto& samples = latent.at("samples");
    const auto n = positions.shape.at(0);
    if (!n || n > 65536 || positions.dtype != "F32" || positions.shape != std::vector<std::size_t>{n, 3} ||
        samples.dtype != "F32" || samples.shape != std::vector<std::size_t>{1, 32, n, 1})
        throw std::runtime_error("expected 1024 shape stages");
    std::vector<float> coords(3 * n), values(32 * n);
    xyz.read(positions, coords.data(), positions.bytes);
    latent.read(samples, values.data(), samples.bytes);
    std::vector<Cell> cells;
    cells.reserve(n);
    for (std::size_t i = 0; i < coords.size(); i += 3)
        cells.push_back({int(coords[i]), int(coords[i + 1]), int(coords[i + 2])});
    Subdivision guide;
    const auto start = Clock::now();
    auto field = decode_shape(weights, cells, values, 1024, false, 0, &guide);
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    std::cout << "cells=" << field.cells.size() << " peak_bytes=" << peak << " decode_ms=" << ms << '\n';
}
} // namespace

int main(int argc, char** argv) try {
    if ((argc == 3 || (argc == 4 && std::string_view(argv[3]) == "arena")) &&
        std::string_view(argv[1]) == "attention") {
        const std::string_view value(argv[2]);
        int n = 0;
        const auto end = value.data() + value.size();
        const auto result = std::from_chars(value.data(), end, n);
        if (result.ec != std::errc{} || result.ptr != end) throw std::invalid_argument("invalid token count");
        bench_attention(n, argc == 4);
    } else if (argc == 4 && std::string_view(argv[1]) == "shape") {
        bench_shape(argv[2], argv[3]);
    } else {
        throw std::invalid_argument("pi3d_profile attention TOKENS [arena] | pi3d_profile shape SHAPE_VAE STAGES_DIR");
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
