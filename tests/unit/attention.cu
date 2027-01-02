#include "kernels/attention.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

constexpr int tokens = 4096, heads = 12, dim = 128, width = heads * dim;
using Head = std::array<double, dim>;
template <typename T> using Buffer = std::unique_ptr<T, decltype(&cudaFree)>;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(status));
}

template <typename T = float> Buffer<T> allocate(std::size_t bytes) {
    void* ptr = nullptr;
    if (bytes) check(cudaMalloc(&ptr, bytes));
    return {static_cast<T*>(ptr), cudaFree};
}

template <typename T> Buffer<T> upload(const std::vector<T>& input) {
    const auto bytes = input.size() * sizeof(T);
    auto device = allocate<T>(bytes);
    if (bytes) check(cudaMemcpy(device.get(), input.data(), bytes, cudaMemcpyHostToDevice));
    return device;
}

// Scalar double-precision reference, independent of the GPU tiling and reductions.
Head normalized(const float* x, const float* gamma, int token, bool rotary, const std::vector<int>& xyz) {
    double sum = 0;
    for (int i = 0; i < dim; ++i)
        sum += double(x[i]) * x[i];
    Head result;
    const double rms = std::sqrt(sum / dim + FLT_EPSILON);
    for (int i = 0; i < dim; ++i)
        result[i] = x[i] / rms * gamma[i];
    if (rotary) {
        const int dense[] = {token / 256, token / 16 % 16, token % 16};
        const int* pos = xyz.empty() ? dense : &xyz[token * 3];
        int i = 0;
        for (int axis = 0; axis < 3; ++axis) {
            for (int j = 0; j < 21; ++j, i += 2) {
                const double angle = pos[axis] / std::pow(10000.0, j / 21.0);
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
    std::vector<int> xyz;

    const float* at(int token, int part, int h) const {
        if (self) return &query[((3 * token + part) * heads + h) * dim];
        if (part == 0) return &query[(token * heads + h) * dim];
        return &kv[((2 * token + part - 1) * heads + h) * dim];
    }

    Head reference(int token, int h) const {
        const auto q = normalized(at(token, 0, h), &gamma_q[h * dim], token, self, xyz);
        std::vector<double> scores(keys);
        for (int j = 0; j < keys; ++j) {
            const auto k = normalized(at(j, 1, h), &gamma_k[h * dim], j, self, xyz);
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

Inputs random_inputs(int queries, int keys, bool self) {
    std::mt19937 generator(1234);
    auto random = [&](int count) {
        std::vector<float> data(count);
        for (float& x : data)
            x = float(generator()) * 0x1p-31f - 1.0f;
        return data;
    };
    return {keys,
            self,
            random(queries * width * (self ? 3 : 1)),
            random(self ? 0 : keys * width * 2),
            random(width),
            random(width),
            {}};
}

void compare_cross_workspaces(cublasHandle_t handle) {
    constexpr int queries = 2049, keys = 4101;
    const auto input = random_inputs(queries, keys, false);
    auto gq = upload(input.gamma_q), gk = upload(input.gamma_k);
    // Enough for a pair of heads including the last row, but not all heads.
    constexpr std::size_t expanded = 17 * 1024 * 1024;
    auto scratch = allocate(expanded * sizeof(float));
    auto attend = [&](std::size_t scores) {
        // Both projections are normalized in place.
        auto q = upload(input.query), kv = upload(input.kv);
        auto output = allocate(queries * width * sizeof(float));
        pi3d::attention(handle, q.get(), kv.get(), queries, keys, nullptr, gq.get(), gk.get(), output.get(),
                        {scratch.get(), scores});
        return output;
    };
    auto compact = attend(pi3d::attention_workspace(queries, keys) / sizeof(float));
    auto larger = attend(expanded);
    for (int token : {0, 255, 256, 383, 384, 1535, 1536, 1919, 1920, queries - 2, queries - 1}) {
        std::array<float, width> a, b;
        check(cudaMemcpy(a.data(), compact.get() + token * width, width * sizeof(float),
                         cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(), larger.get() + token * width, width * sizeof(float),
                         cudaMemcpyDeviceToHost));
        for (int i = 0; i < width; ++i) {
            if (a[i] != b[i]) {
                std::cerr << "cross token=" << token << " head=" << i / dim << " dim=" << i % dim
                          << " compact " << a[i] << ", expanded " << b[i] << '\n';
                throw std::runtime_error("cross-attention changed with workspace size");
            }
        }
    }
}

void long_probabilities(cublasHandle_t handle, int keys) {
    // One unit weight per lane, then weights near exp(-18). Each rounds away when added
    // to one, but a tree summing the small weights first would change the denominator.
    std::vector<float> query(width), kv(2 * keys * width);
    query[0] = 1.f;
    kv[width] = 1.f;
    for (int j = 256; j < keys; ++j) {
        kv[2 * j * width] = -.1f;
        kv[2 * j * width + 1] = 1.f;
    }
    auto q = upload(query), pair = upload(kv);
    auto gq = upload(std::vector<float>(width, 1.f)), gk = upload(std::vector<float>(width, 16.f));
    auto out = allocate(width * sizeof(float));
    const auto bytes = pi3d::attention_workspace(1, keys);
    auto scratch = allocate(bytes);
    pi3d::attention(handle, q.get(), pair.get(), 1, keys, nullptr, gq.get(), gk.get(), out.get(),
                    {scratch.get(), bytes / sizeof(float)});
    float probability;
    check(cudaMemcpy(&probability, out.get(), sizeof(float), cudaMemcpyDeviceToHost));
    if (probability != 1.f / 256) throw std::runtime_error("long softmax changed summation order");
}

void run(cublasHandle_t handle, int queries, int keys, bool self) {
    auto input = random_inputs(queries, keys, self);
    if (self && queries != tokens) {
        input.xyz.resize(3 * queries);
        for (int t = 0; t < queries; ++t) {
            // Distinct, non-monotonic positions across a 64^3 grid.
            const int pos = (7919 * t + 0x31efb) % (64 * 64 * 64);
            input.xyz[t * 3] = pos / 4096;
            input.xyz[t * 3 + 1] = pos / 64 % 64;
            input.xyz[t * 3 + 2] = pos % 64;
        }
    }
    const int aligned = std::min(0x357, queries - 1);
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
            input.kv[2 * (keys - 1) * width + ch] = input.query[aligned * width + ch];
        }
    }

    // A zero query gain makes one head exactly uniform. Its output is sensitive
    // to reassociation even when a split reduction passes the tolerance checks.
    constexpr int uniform = 9;
    if (self) std::fill_n(input.gamma_q.begin() + uniform * dim, dim, 0.f);
    const auto compact = pi3d::attention_workspace(queries, keys);
    if (compact > 64 * 1024 * 1024) throw std::runtime_error("attention workspace exceeds 64 MiB");
    const bool expanded = self && queries > 8192;
    const auto bytes = expanded ? 7168 * queries * sizeof(float) : compact;
    auto q = upload(input.query), kv = upload(input.kv);
    auto gq = upload(input.gamma_q), gk = upload(input.gamma_k);
    auto xyz = upload(input.xyz);
    auto output = allocate(queries * width * sizeof(float)), scratch = allocate(bytes);
    auto attend = [&](std::span<float> scores) {
        pi3d::attention(handle, q.get(), kv.get(), queries, keys, xyz.get(), gq.get(), gk.get(), output.get(),
                        scores);
    };
    if (expanded) {
        bool rejected = false;
        try {
            attend({scratch.get(), compact / sizeof(float) - 1});
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected) throw std::runtime_error("attention accepted undersized workspace");
    }
    check(cudaMemset(scratch.get(), 0xff, bytes)); // NaNs expose reads past the last key.
    attend({scratch.get(), bytes / sizeof(float)});

    if (self && queries > 2048) {
        std::array<float, dim> actual;
        check(cudaMemcpy(actual.data(), output.get() + uniform * dim, sizeof(actual), cudaMemcpyDeviceToHost));
        for (int i = 0; i < dim; ++i) {
            float expected = 0;
            for (int j = 0; j < keys; ++j)
                expected = std::fma(1.f / keys, input.at(j, 2, uniform)[i], expected);
            if (actual[i] != expected) throw std::runtime_error("self-attention changed key reduction order");
        }
    }
    auto probe = [&](int token, int h) {
        const auto expected = input.reference(token, h);
        std::array<float, dim> actual;
        check(cudaMemcpy(actual.data(), output.get() + token * width + h * dim, dim * sizeof(float),
                         cudaMemcpyDeviceToHost));
        for (int i = 0; i < dim; ++i) {
            if (!std::isfinite(actual[i]) || std::abs(actual[i] - expected[i]) > 2e-5) {
                std::cerr << (self ? "self" : "cross") << " Q=" << queries << " K=" << keys
                          << " token=" << token << " head=" << h << " dim=" << i << " expected "
                          << expected[i] << ", got " << actual[i] << '\n';
                throw std::runtime_error("attention mismatch");
            }
        }
    };
    const std::pair<int, int> probes[] = {{0, 0},       {255, 1},   {256, 3},
                                          {aligned, 7}, {0xc4a, 4}, {queries - 1, 11}};
    for (auto [token, h] : probes)
        if (token < queries) probe(token, h);
    if (expanded) {
        // Both expanded cases fit 27 chunks of 128 queries per head pair.
        constexpr int tile = 27 * 128;
        probe(127, 0);
        probe(128, 1);
        probe(queries - 129, 10);
        probe(queries - 128, 11);
        probe(tile - 1, 1);
        probe(tile, 0);
        probe(2 * tile - 1, 10);
        probe(2 * tile, 11);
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
        if (pi3d::attention_workspace(65536, 65536) > 64 * 1024 * 1024)
            throw std::runtime_error("attention workspace exceeds 64 MiB at maximum length");
        run(handle, tokens, 1, false);
        run(handle, tokens, 7, false);
        run(handle, tokens, 513, false);
        run(handle, tokens, tokens, true);
        run(handle, 1, 1, true);
        run(handle, 2048, 2048, true);
        run(handle, 2049, 2049, true);
        run(handle, 4101, 4101, true);
        run(handle, 8193, 8193, true);
        run(handle, 10241, 10241, true); // One query left after complete 128-row panels.
        run(handle, 259, 1029, false);
        run(handle, 259, 4101, false);
        compare_cross_workspaces(handle);
        run(handle, 3, 9999, false);
        run(handle, 773, 10905, false);
        run(handle, 641, 12257, false);
        run(handle, 391, 16385, false);
        run(handle, 1, 16385, false);
        for (int keys : {16385, 24576, 24577, 32768, 32769})
            long_probabilities(handle, keys);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
