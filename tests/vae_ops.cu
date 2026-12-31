#include "geometry.hpp"
#include "ops.hpp"
#include "vae_ops.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace {
namespace fs = std::filesystem;
using pi3d::Cell;
using pi3d::check;
using pi3d::VaeOps;
constexpr int ci = 2, co = 3;
constexpr std::array conv_bias{.5f, -1.f, .125f};
constexpr std::array gain{.5f, -1.25f, 2.f};
constexpr std::array shift{.125f, .75f, -.5f};
constexpr std::array matrix{.5f, -1.f, .25f, .125f, .375f, 1.f};
constexpr std::array linear_bias{-.75f, .5f};

struct TempDir {
    fs::path path;
    TempDir() {
        std::random_device rng;
        do {
            path = fs::temp_directory_path() / ("pi3d-vae-" + std::to_string(rng()));
        } while (!fs::create_directory(path));
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

float coefficient(int out, int in, int dx, int dy, int dz) {
    return ((13 * out + 11 * in + 7 * dx + 3 * dy + 17 * dz + 31) % 31 - 15) / 16.f;
}

void fixture(const fs::path& path) {
    nlohmann::json header;
    std::vector<std::uint16_t> data;
    auto tensor = [&](const char* name, std::vector<int> shape, std::span<const float> values) {
        const auto start = data.size() * 2;
        // All fixture parameters are exactly representable in BF16.
        for (float v : values)
            data.push_back(static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(v) >> 16));
        header[name] = {{"dtype", "BF16"}, {"shape", shape}, {"data_offsets", {start, data.size() * 2}}};
    };
    std::vector<float> dense(co * ci * 27), sparse(co * ci * 27);
    for (int o = 0; o < co; ++o)
        for (int c = 0; c < ci; ++c)
            for (int k = 0; k < 27; ++k) {
                const float w = coefficient(o, c, k / 9 - 1, k / 3 % 3 - 1, k % 3 - 1);
                dense[(o * ci + c) * 27 + k] = w;
                sparse[(o * 27 + k) * ci + c] = w;
            }
    tensor("grid.weight", {co, ci, 3, 3, 3}, dense);
    tensor("grid.bias", {co}, conv_bias);
    tensor("subm.weight", {co, 3, 3, 3, ci}, sparse);
    tensor("subm.bias", {co}, conv_bias);
    tensor("norm.weight", {co}, gain);
    tensor("norm.bias", {co}, shift);
    tensor("linear.weight", {ci, co}, matrix);
    tensor("linear.bias", {ci}, linear_bias);
    auto text = header.dump();
    text.append((8 - text.size() % 8) % 8, ' ');
    const std::uint64_t n = text.size();
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(&n), sizeof(n));
    file << text;
    file.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(std::uint16_t));
    file.close();
}

template <class T> auto upload(VaeOps& ops, const std::vector<T>& x) {
    auto p = ops.allocate<T>(x.size());
    if (!x.empty()) check(cudaMemcpy(p.get(), x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

void compare(const std::string& name, const float* device, const std::vector<double>& expected) {
    std::vector<float> actual(expected.size());
    check(cudaMemcpy(actual.data(), device, actual.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (!std::isfinite(actual[i]) ||
            std::abs(actual[i] - expected[i]) > 2e-6 * (1 + std::abs(expected[i])))
            throw std::runtime_error(name + "[" + std::to_string(i) + "]: expected " +
                                     std::to_string(expected[i]) + ", got " + std::to_string(actual[i]));
    }
}

void convolution(const pi3d::Weights& weights, bool sparse) {
    std::vector<Cell> cells;
    std::vector<int> map;
    if (sparse) {
        cells = {{1, 1, 1}, {2, 0, 1}, {0, 1, 2}, {0, 1, 0}, {2, 2, 1},
                 {1, 0, 2}, {2, 1, 1}, {0, 2, 1}, {2, 1, 0}};
        for (auto [x, y, z] : cells)
            for (int a = x - 1; a <= x + 1; ++a)
                for (int b = y - 1; b <= y + 1; ++b)
                    for (int c = z - 1; c <= z + 1; ++c) {
                        auto pos = std::find(cells.begin(), cells.end(), Cell{a, b, c});
                        map.push_back(pos == cells.end() ? -1 : static_cast<int>(pos - cells.begin()));
                    }
    } else {
        for (int x = 0; x < 3; ++x)
            for (int y = 0; y < 3; ++y)
                for (int z = 0; z < 3; ++z)
                    cells.push_back({x, y, z});
    }
    const int rows = static_cast<int>(cells.size());
    std::vector<float> x(rows * ci);
    for (int i = 0; i < rows * ci; ++i)
        x[i] = (i * 19 % 37 - 18) / 8.f;
    // Sum directly over occupied positions, independent of patch layout and the neighbor map.
    std::vector<double> expected;
    for (auto p : cells) {
        for (int o = 0; o < co; ++o) {
            double sum = conv_bias[o];
            for (int r = 0; r < rows; ++r) {
                const int a = cells[r].x - p.x, b = cells[r].y - p.y, c = cells[r].z - p.z;
                if (std::abs(a) > 1 || std::abs(b) > 1 || std::abs(c) > 1) continue;
                for (int j = 0; j < ci; ++j)
                    sum += x[r * ci + j] * coefficient(o, j, a, b, c);
            }
            expected.push_back(sum);
        }
    }
    // Leave room for only four patches; both cases have a partial final tile.
    const auto bytes = (rows * (ci + co) + co * (27 * ci + 1) + 4 * 27 * ci) * sizeof(float);
    VaeOps ops(weights, bytes + map.size() * sizeof(int));
    auto input = upload(ops, x);
    auto neighbors = upload(ops, map);
    const std::string name = sparse ? "subm" : "grid";
    auto run = [&] { return ops.conv(name, input.get(), rows, ci, co, 3, neighbors.get()); };
    auto held = ops.allocate<std::byte>(3 * 27 * ci * sizeof(float) + 1);
    try {
        run();
        throw std::logic_error("convolution exceeded the device budget");
    } catch (const std::runtime_error& e) {
        if (std::string(e.what()).find("budget") == std::string::npos) throw;
    }
    held.reset();
    auto result = run();
    compare(name, result.get(), expected);
}

void affine(const pi3d::Weights& weights) {
    VaeOps ops(weights, 0);
    const std::vector<float> x{2.f, -.5f, 1.f, -.75f, -.75f, -.75f, 1.f, 1.125f, 1.25f};
    const int rows = static_cast<int>(x.size()) / co;
    constexpr float eps = .03125f;
    auto silu = [](double v) { return v / (1. + std::exp(-v)); };
    for (bool named : {false, true}) {
        std::vector<double> norm, linear;
        for (int r = 0; r < rows; ++r) {
            const auto* p = x.data() + r * co;
            const double mean = (p[0] + p[1] + p[2]) / 3.;
            double variance = 0;
            for (int i = 0; i < co; ++i)
                variance += (p[i] - mean) * (p[i] - mean) / co;
            for (int i = 0; i < co; ++i) {
                const double z = (p[i] - mean) / std::sqrt(variance + eps);
                norm.push_back(named ? silu(z * gain[i] + shift[i]) : z);
            }
            for (int o = 0; o < ci; ++o) {
                double sum = linear_bias[o];
                for (int i = 0; i < co; ++i)
                    sum += norm[r * co + i] * matrix[o * co + i];
                linear.push_back(named ? sum : silu(sum));
            }
        }
        auto input = upload(ops, x);
        ops.norm(named ? "norm" : "", input.get(), rows, co, eps, named);
        compare("norm", input.get(), norm);
        auto y = ops.linear("linear", input.get(), rows, co, ci, !named);
        compare("linear", y.get(), linear);
    }
}
} // namespace

int main() try {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && !count))
        return 77;
    check(status);
    const TempDir dir;
    const auto path = dir.path / "vae.safetensors";
    fixture(path);
    const pi3d::Weights weights(path);
    convolution(weights, false);
    convolution(weights, true);
    affine(weights);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
