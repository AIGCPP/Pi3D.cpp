#include "kernels/ops.hpp"

#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
using pi3d::check;
constexpr int group = 256, rows = 5, outputs = 16;

// Direct Kronecker product, independent of the GPU's butterfly implementation.
struct H256 {
    std::int8_t sign[group][group];
    H256() {
        constexpr int h4[4][4] = {{1, 1, 1, -1}, {1, 1, -1, 1}, {1, -1, 1, 1}, {-1, 1, 1, 1}};
        for (int r = 0; r < group; ++r)
            for (int c = 0; c < group; ++c) {
                int v = 1;
                for (int i = 0; i < 8; i += 2)
                    v *= h4[(r >> i) & 3][(c >> i) & 3];
                sign[r][c] = static_cast<std::int8_t>(v);
            }
    }
};

template <class T> auto device(std::size_t n, const T* src = nullptr) {
    T* p = nullptr;
    check(cudaMalloc(&p, n * sizeof(T)));
    std::unique_ptr<T, decltype(&cudaFree)> owner(p, cudaFree);
    if (src) check(cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyHostToDevice));
    return owner;
}

void test_cached_row() {
    constexpr int width = 257, count = rows * width;
    float x[count];
    for (int i = 0; i < count; ++i)
        x[i] = (i % width - 128) * .25f;
    x[count - 1] = std::nextafter(x[width - 1], INFINITY);
    auto dx = device(count, x);
    auto scratch = device<int>(1);
    if (!pi3d::uniform_row(rows, width, dx.get(), scratch.get()).empty())
        throw std::runtime_error("uniform_row missed a one-ULP difference at the tail");

    check(cudaMemcpy(dx.get() + count - 1, x + width - 1, sizeof(float), cudaMemcpyHostToDevice));
    const auto row = pi3d::uniform_row(rows, width, dx.get(), scratch.get());
    if (row.size() != width) throw std::runtime_error("uniform_row rejected identical rows after a mismatch");
    for (int j = 0; j < width; ++j)
        if (row[j] != x[j]) throw std::runtime_error("uniform_row returned the wrong bias");

    const float invalid[][2] = {{0.f, -0.f}, {INFINITY, INFINITY}, {NAN, NAN}};
    for (const auto& pair : invalid) {
        check(cudaMemcpy(dx.get(), pair, sizeof(pair), cudaMemcpyHostToDevice));
        if (!pi3d::uniform_row(2, 1, dx.get(), scratch.get()).empty())
            throw std::runtime_error("uniform_row accepted mixed signed zeros or non-finite values");
    }

    for (int i = 0; i < count; ++i)
        x[i] = float(i);
    check(cudaMemcpy(dx.get(), x, sizeof(x), cudaMemcpyHostToDevice));
    auto bias = device(width, row.data());
    pi3d::add_bias(rows, width, dx.get(), bias.get());
    check(cudaMemcpy(x, dx.get(), sizeof(x), cudaMemcpyDeviceToHost));
    for (int i = 0; i < count; ++i)
        if (x[i] != float(i) + row[i % width]) throw std::runtime_error("add_bias mismatch");
}

void run(cublasHandle_t handle, int k) {
    const H256 h;
    std::vector<float> rotated(rows * k), x(rows * k);
    std::vector<std::int8_t> weights(outputs * k);
    float bias[outputs], scales[outputs];
    for (int n = 0; n < outputs; ++n) {
        scales[n] = (n + 1) / 4096.f;
        bias[n] = (n - 2) * .25f;
        for (int j = 0; j < k; ++j)
            weights[n * k + j] = n == 0 ? 127 : ((j * 41 + n * 23 + j / 53 * n) % 255) - 127;
    }
    // H is its own inverse. Specify the rotated values first for exact ties and
    // exact row maxima, even with groups of different amplitudes. Row 0 stays zero.
    const float scale[rows] = {1e-30f, 1.f, 2.f, .5f, .125f};
    constexpr float ties[] = {.5f, 1.5f, 2.5f, 3.5f, -.5f, -1.5f, -2.5f, -3.5f, 126.5f, -126.5f};
    for (int j = 0; j < k; ++j) {
        rotated[k + j] = ties[j % 10];
        rotated[2 * k + j] = ((j * 13 % 141) - 70.25f) * (j < group ? 2.f : .25f);
        rotated[3 * k + j] = 63.5f;
        rotated[4 * k + j] = ((j * 7 % 47) - 20.25f) * .125f;
    }
    rotated[k] = 127.f;
    rotated[3 * k - 1] = -254.f;
    rotated[5 * k - 1] = 127.f * .125f;
    for (int g = 0; g < rows * k; g += group)
        for (int i = 0; i < group; ++i) {
            double value = 0;
            for (int j = 0; j < group; ++j)
                value += h.sign[i][j] * rotated[g + j];
            x[g + i] = static_cast<float>(value / 16.);
        }

    auto dx = device(x.size(), x.data());
    auto dw = device(weights.size(), weights.data());
    auto ds = device(outputs, scales), db = device(outputs, bias);
    auto scratch = device<std::byte>(pi3d::linear_workspace(rows, k));
    auto dy = device<float>(rows * outputs);
    const auto packed = pi3d::convrot_quantize(rows, k, dx.get(), scratch.get());
    dx.reset();
    pi3d::convrot_linear(handle, packed, outputs, dw.get(), ds.get(), db.get(), dy.get());
    float actual[rows * outputs];
    check(cudaMemcpy(actual, dy.get(), sizeof(actual), cudaMemcpyDeviceToHost));
    for (int r = 0; r < rows; ++r) {
        for (int n = 0; n < outputs; ++n) {
            int sum = 0;
            for (int j = 0; j < k; ++j)
                sum += int(std::nearbyint(rotated[r * k + j] / scale[r])) * weights[n * k + j];
            float expected = float(sum) * (scale[r] * scales[n]) + bias[n];
            const float got = actual[r * outputs + n];
            if (!std::isfinite(got) || std::abs(expected - got) > 2e-6f * (1.f + std::abs(expected))) {
                std::cerr << "K=" << k << " row=" << r << " column=" << n << " expected " << expected
                          << " got " << got << '\n';
                throw std::runtime_error("ConvRot mismatch");
            }
        }
    }
}

// Materialize FP32 GELU before rotation, as in the unfused sampling pipeline.
__global__ void activate(float* values) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float a = values[i];
    values[i] = .5f * a * (1.f + tanhf(.7978845608028654f * (a + .044715f * a * a * a)));
}

void test_gelu(cublasHandle_t handle) {
    constexpr int n = 65, width = 8192;
    std::vector<std::int8_t> codes(n * group), weights(width * group);
    std::vector<float> scales(n), weights_scale(width), bias(width);
    unsigned state = 13;
    auto next = [&] { return state = state * 1664525u + 1013904223u; };
    for (auto& c : codes) c = int(next() >> 24) - 128;
    for (auto& w : weights) w = int(next() >> 24) - 128;
    for (auto& s : scales) s = (next() >> 10) * 1e-9f;
    for (auto& s : weights_scale) s = (next() >> 10) * 1e-9f;
    for (auto& b : bias) b = int(next()) * 1e-10f;
    auto x = device(codes.size(), codes.data()), w = device(weights.size(), weights.data());
    auto sx = device(n, scales.data()), sw = device(width, weights_scale.data());
    auto b = device(width, bias.data());
    const pi3d::QuantizedRows input{x.get(), sx.get(), n, group};
    auto wide = device<float>(n * width);
    const auto bytes = pi3d::linear_workspace(n, width);
    auto scratch = device<std::byte>(bytes);
    pi3d::convrot_linear(handle, input, width, w.get(), sw.get(), b.get(), wide.get());
    activate<<<n * width / group, group>>>(wide.get());
    check(cudaGetLastError());
    pi3d::convrot_quantize(n, width, wide.get(), scratch.get());
    std::vector<std::byte> expected(bytes), actual(bytes);
    check(cudaMemcpy(expected.data(), scratch.get(), bytes, cudaMemcpyDeviceToHost));
    check(cudaMemset(scratch.get(), 0, bytes));
    const auto packed = pi3d::convrot_gelu(handle, input, width, w.get(), sw.get(), b.get(), wide.get(),
                                           scratch.get());
    check(cudaMemcpy(actual.data(), packed.values, n * width, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(actual.data() + n * width, packed.scales, n * sizeof(float), cudaMemcpyDeviceToHost));
    if (actual != expected) throw std::runtime_error("Fused GELU changed a ConvRot code or row scale");
}
} // namespace

int main() {
    try {
        int count = 0;
        const auto status = cudaGetDeviceCount(&count);
        if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
            (status == cudaSuccess && !count))
            return 77;
        check(status);
        test_cached_row();
        cublasHandle_t h;
        check(cublasCreate(&h));
        std::unique_ptr<cublasContext, decltype(&cublasDestroy)> owner(h, cublasDestroy);
        for (int k : {1024, 1536, 2048, 8192})
            run(h, k);
        test_gelu(h);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
