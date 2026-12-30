#include "attention.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

constexpr int tokens = 4096, heads = 12, dim = 128, width = heads * dim;
using Head = std::array<double, dim>;
using Buffer = std::unique_ptr<float, decltype(&cudaFree)>;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(status));
}

Buffer allocate(std::size_t bytes) {
    void* ptr = nullptr;
    if (bytes) check(cudaMalloc(&ptr, bytes));
    return {static_cast<float*>(ptr), cudaFree};
}

Buffer upload(const std::vector<float>& input) {
    const auto bytes = input.size() * sizeof(float);
    auto device = allocate(bytes);
    if (bytes) check(cudaMemcpy(device.get(), input.data(), bytes, cudaMemcpyHostToDevice));
    return device;
}

// Scalar double-precision reference, independent of the GPU tiling and reductions.
Head normalized(const float* x, const float* gamma, int token, bool rotary) {
    double sum = 0;
    for (int i = 0; i < dim; ++i)
        sum += double(x[i]) * x[i];
    Head result;
    const double rms = std::sqrt(sum / dim + FLT_EPSILON);
    for (int i = 0; i < dim; ++i)
        result[i] = x[i] / rms * gamma[i];
    if (rotary) {
        int i = 0;
        for (int coord : {token / 256, token / 16 % 16, token % 16}) {
            for (int j = 0; j < 21; ++j, i += 2) {
                const double angle = coord / std::pow(10000.0, j / 21.0);
                const double c = std::cos(angle), s = std::sin(angle);
                const double a = result[i], b = result[i + 1];
                result[i] = c * a - s * b;
                result[i + 1] = s * a + c * b;
            }
        }
    }
    return result;
}

struct Inputs {
    int keys;
    bool self;
    std::vector<float> query, kv, gamma_q, gamma_k;

    const float* at(int token, int part, int h) const {
        if (self) return &query[((3 * token + part) * heads + h) * dim];
        if (part == 0) return &query[(token * heads + h) * dim];
        return &kv[((2 * token + part - 1) * heads + h) * dim];
    }

    Head reference(int token, int h) const {
        const auto q = normalized(at(token, 0, h), &gamma_q[h * dim], token, self);
        std::vector<double> scores(keys);
        for (int j = 0; j < keys; ++j) {
            const auto k = normalized(at(j, 1, h), &gamma_k[h * dim], j, self);
            double dot = 0;
            for (int i = 0; i < dim; ++i)
                dot += q[i] * k[i];
            scores[j] = dot / std::sqrt(double(dim));
        }
        const double peak = *std::max_element(scores.begin(), scores.end());
        Head out{};
        double total = 0;
        for (int j = 0; j < keys; ++j) {
            const double weight = std::exp(scores[j] - peak);
            const float* v = at(j, 2, h);
            for (int i = 0; i < dim; ++i)
                out[i] += weight * v[i];
            total += weight;
        }
        for (double& x : out)
            x /= total;
        return out;
    }
};

void run(cublasHandle_t handle, int keys, bool self) {
    std::mt19937 generator(1234);
    auto random = [&](int count) {
        std::vector<float> data(count);
        for (float& x : data)
            x = float(generator()) * 0x1p-31f - 1.0f;
        return data;
    };
    Inputs input{keys,
                 self,
                 random(tokens * width * (self ? 3 : 1)),
                 random(self ? 0 : keys * width * 2),
                 random(width),
                 random(width)};
    for (int i = 0; i < width; ++i) {
        input.gamma_q[i] = 1.0f + 0.6f * input.gamma_q[i];
        input.gamma_k[i] = 0.9f + 0.5f * input.gamma_k[i];
    }
    for (int i = 0; i < dim; ++i) {
        input.query[i] *= 0.0004f; // RMS is comparable to sqrt(FLT_EPSILON).
        if (!self && keys > 1) {
            input.kv[2 * width + 3 * dim + i] *= 0.0003f;
            // An aligned Q/K pair with a logit large enough to overflow naive expf.
            const int ch = 7 * dim + i;
            input.gamma_q[ch] = 5.0f;
            input.gamma_k[ch] = 3.0f;
            input.kv[ch] = input.query[0x357 * width + ch];
        }
    }

    const auto bytes = pi3d::attention_workspace(keys);
    if (bytes > 64 * 1024 * 1024) throw std::runtime_error("attention workspace exceeds 64 MiB");
    auto q = upload(input.query), kv = upload(input.kv);
    auto gq = upload(input.gamma_q), gk = upload(input.gamma_k);
    auto output = allocate(tokens * width * sizeof(float)), scratch = allocate(bytes);
    pi3d::attention(handle, q.get(), kv.get(), keys, gq.get(), gk.get(), output.get(), scratch.get());

    constexpr std::pair<int, int> probes[] = {{0, 0}, {255, 1}, {256, 3}, {0x357, 7}, {0xc4a, 4}, {4095, 11}};
    for (auto [token, h] : probes) {
        const auto expected = input.reference(token, h);
        std::array<float, dim> actual;
        check(cudaMemcpy(actual.data(), output.get() + token * width + h * dim, dim * sizeof(float),
                         cudaMemcpyDeviceToHost));
        for (int i = 0; i < dim; ++i) {
            if (!std::isfinite(actual[i]) || std::abs(actual[i] - expected[i]) > 2e-5) {
                std::cerr << (self ? "self" : "cross") << " L=" << keys << " token=" << token << " head=" << h
                          << " dim=" << i << " expected " << expected[i] << ", got " << actual[i] << '\n';
                throw std::runtime_error("attention mismatch");
            }
        }
    }
}

} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0 || cudaSetDevice(0) != cudaSuccess) {
        std::cerr << "No usable CUDA device\n";
        return 77;
    }
    try {
        cublasHandle_t handle;
        check(cublasCreate(&handle));
        std::unique_ptr<cublasContext, decltype(&cublasDestroy)> owner(handle, cublasDestroy);
        check(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
        run(handle, 1, false);
        run(handle, 7, false);
        run(handle, 513, false);
        run(handle, tokens, true);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
