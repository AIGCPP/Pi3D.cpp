#include "kernels/vision.hpp"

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
using namespace pi3d::vision;
constexpr int ci = 4, co = 3;
constexpr std::array bias{.25f, -1.f, .5f};
constexpr std::array gain{.5f, -1.25f, 2.f, -.25f};
constexpr std::array shift{.125f, .75f, -.5f, 1.25f};

struct TempDir {
    fs::path path;
    TempDir() {
        std::random_device rng;
        do {
            path = fs::temp_directory_path() / ("pi3d-vision-" + std::to_string(rng()));
        } while (!fs::create_directory(path));
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

float weight(int o, int c, int dy, int dx) {
    return ((o * 7 + c * 11 + dy * 5 + dx * 17 + 93) % 31 - 15) / 32.f;
}

void fixture(const fs::path& path) {
    nlohmann::json header;
    std::vector<std::byte> data;
    auto tensor = [&](const std::string& key, const char* dtype, std::vector<int> shape, const auto& values) {
        const auto start = data.size();
        const auto bytes = std::as_bytes(std::span(values));
        data.insert(data.end(), bytes.begin(), bytes.end());
        header[key] = {{"dtype", dtype}, {"shape", shape}, {"data_offsets", {start, data.size()}}};
    };
    constexpr std::array<std::uint16_t, co> half_bias{0x3400, 0xbc00, 0x3800};
    for (int k : {1, 3, 7}) {
        const auto name = "conv" + std::to_string(k);
        std::vector<float> w;
        for (int o = 0; o < co; ++o)
            for (int c = 0; c < ci; ++c)
                for (int y = 0; y < k; ++y)
                    for (int x = 0; x < k; ++x)
                        w.push_back(weight(o, c, y - k / 2, x - k / 2));
        tensor(name + ".weight", "F32", {co, ci, k, k}, w);
        if (k == 1) {
            tensor("linear.weight", "F32", {co, ci}, w);
            tensor("linear.bias", "F16", {co}, half_bias);
        } else {
            tensor(name + ".bias", "F16", {co}, half_bias);
        }
    }
    std::array<std::uint16_t, ci> bf_gain;
    for (int i = 0; i < ci; ++i)
        bf_gain[i] = std::bit_cast<std::uint32_t>(gain[i]) >> 16;
    tensor("norm.weight", "BF16", {ci}, bf_gain);
    tensor("norm.bias", "F32", {ci}, shift);
    tensor("index", "I64", {1}, std::array<std::int64_t, 1>{42});
    auto text = header.dump();
    text.append((8 - text.size() % 8) % 8, ' ');
    const std::uint64_t n = text.size();
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(&n), sizeof(n));
    file << text;
    file.write(reinterpret_cast<const char*>(data.data()), data.size());
    file.close();
}

void compare(const std::string& name, const Map& result, int channels, const std::vector<double>& expected) {
    if (result.channels != channels || result.size() != expected.size())
        throw std::runtime_error(name + ": wrong output shape");
    const auto actual = result.host();
    for (std::size_t i = 0; i < actual.size(); ++i)
        if (!std::isfinite(actual[i]) ||
            std::abs(actual[i] - expected[i]) > 3e-6 * (1 + std::abs(expected[i])))
            throw std::runtime_error(name + "[" + std::to_string(i) + "]: expected " +
                                     std::to_string(expected[i]) + ", got " + std::to_string(actual[i]));
}

void rejects(const std::string& reason, auto run) {
    try {
        run();
    } catch (const std::runtime_error& e) {
        if (std::string(e.what()).find(reason) != std::string::npos) return;
        throw;
    }
    throw std::runtime_error("Expected failure mentioning " + reason);
}

void budget() {
    set_budget(6 * sizeof(float));
    {
        Map a(1, 2), b(1, 4);
        rejects("budget", [] { Map excess(1, 1); });
        Map moved(std::move(a));
        b = std::move(moved);
        Map reclaimed(2, 2);
        rejects("budget", [] { Map excess(1, 1); });
    }
    Map all(1, 6);
    set_budget(0);
    Map more(1, 7);
}

std::vector<float> values(int count) {
    std::vector<float> x(count);
    for (int i = 0; i < count; ++i)
        x[i] = ((i * 19 + (i / 7) * 3) % 37 - 18) / 8.f;
    return x;
}

void convolution(const Net& net, int k, Padding pad) {
    constexpr int side = 5, rows = side * side;
    const auto x = values(rows * ci);
    auto position = [pad](int v) {
        if (v >= 0 && v < side) return v;
        if (pad == Padding::zero) return -1;
        if (pad == Padding::replicate) return v < 0 ? 0 : side - 1;
        const int cycle = 2 * (side - 1), phase = std::abs(v) % cycle;
        return std::min(phase, cycle - phase);
    };
    const bool biased = k != 1;
    std::vector<double> expected;
    for (int y = 0; y < side; ++y)
        for (int u = 0; u < side; ++u)
            for (int o = 0; o < co; ++o) {
                double sum = biased ? bias[o] : 0.;
                for (int dy = -k / 2; dy <= k / 2; ++dy)
                    for (int dx = -k / 2; dx <= k / 2; ++dx) {
                        const int a = position(y + dy), b = position(u + dx);
                        if (a < 0 || b < 0) continue;
                        for (int c = 0; c < ci; ++c)
                            sum += weight(o, c, dy, dx) * x[(a * side + b) * ci + c];
                    }
                expected.push_back(sum);
            }
    const auto image = upload(x, rows, ci);
    const auto name = "conv" + std::to_string(k);
    // Four patches per tile force the last pixel into a partial tile.
    set_budget((rows * (ci + co) + co + (co + 4) * ci * k * k) * sizeof(float));
    compare(name, net.conv(name, image, co, k, pad, biased), co, expected);
    set_budget(0);
    if (k == 1) {
        compare("linear without bias", net.linear("linear", image, co, false), co, expected);
        for (int i = 0; i < rows * co; ++i)
            expected[i] += bias[i % co];
        compare("linear", net.linear("linear", image, co), co, expected);
    }
}

void normalization(const Net& net) {
    constexpr int rows = 1029, count = rows * ci;
    constexpr float eps = .03125f;
    auto x = values(count);
    std::fill_n(x.begin(), ci, 1.25f);
    for (int i = ci - 1; i < count; i += ci)
        x[i] = 1.25f;
    // Zero denotes per-row layer norm; group norm always spans all spatial rows.
    for (int groups : {0, 1, 2, 4}) {
        const int partitions = groups ? groups : rows;
        auto part = [groups](int i) { return groups ? i % ci / (ci / groups) : i / ci; };
        std::vector<double> means(partitions), vars(partitions), expected(count);
        for (int i = 0; i < count; ++i)
            means[part(i)] += x[i];
        for (auto& mean : means)
            mean /= count / partitions;
        for (int i = 0; i < count; ++i) {
            const double d = x[i] - means[part(i)];
            vars[part(i)] += d * d;
        }
        for (int i = 0; i < count; ++i) {
            const double z = (x[i] - means[part(i)]) / std::sqrt(vars[part(i)] / (count / partitions) + eps);
            expected[i] = gain[i % ci] * z + shift[i % ci];
        }
        auto input = upload(x, rows, ci);
        if (groups)
            net.group_norm("norm", input, groups, eps);
        else
            net.layer_norm("norm", input, eps);
        compare("normalization " + std::to_string(groups), input, ci, expected);
    }
    auto input = upload(x, rows, ci);
    rejects("norm", [&] { net.group_norm("norm", input, 3); });
    rejects("square", [&] { resize(input, 2); });
}

void image_ops() {
    const auto x = values(18);
    const auto image = upload(x, 9, 2);
    for (bool corners : {true, false})
        for (int side : {1, 2, 5}) {
            auto coord = [=](int v) {
                if (corners) return side == 1 ? 0. : v * 2. / (side - 1);
                return std::clamp((v + .5) * 3. / side - .5, 0., 2.);
            };
            std::vector<double> expected;
            for (int i = 0; i < side * side; ++i)
                for (int c = 0; c < 2; ++c) {
                    const double u = coord(i % side), v = coord(i / side);
                    double sum = 0.;
                    for (int y = 0; y < 3; ++y)
                        for (int a = 0; a < 3; ++a)
                            sum += x[(y * 3 + a) * 2 + c] * std::max(0., 1. - std::abs(u - a)) *
                                   std::max(0., 1. - std::abs(v - y));
                    expected.push_back(sum);
                }
            compare("bilinear", resize(image, side, corners), 2, expected);
        }
    const auto mono = upload(std::span(x).first(9), 9, 1);
    std::vector<double> joined;
    for (int i = 0; i < 9; ++i)
        joined.insert(joined.end(), {x[i], x[i * 2], x[i * 2 + 1]});
    compare("concat", concat({&mono, &image}), 3, joined);
    const auto other = upload(x, 6, 3);
    rejects("concatenation", [&] { concat({&image, &other}); });
    rejects("shape", [&] { upload(x, 9, 3); });

    for (auto mode : {Activation::gelu, Activation::silu, Activation::sigmoid, Activation::relu}) {
        std::vector<double> expected;
        for (double v : x) {
            if (mode == Activation::gelu) expected.push_back(.5 * v * (1. + std::erf(v / std::sqrt(2.))));
            if (mode == Activation::silu) expected.push_back(v / (1. + std::exp(-v)));
            if (mode == Activation::sigmoid) expected.push_back(1. / (1. + std::exp(-v)));
            if (mode == Activation::relu) expected.push_back(std::max(0., v));
        }
        auto input = upload(x, 9, 2);
        activate(input, mode);
        compare("activation", input, 2, expected);
    }
}
} // namespace

int main() try {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
        (status == cudaSuccess && !count))
        return 77;
    pi3d::check(status);
    const TempDir dir;
    const auto path = dir.path / "vision.safetensors";
    fixture(path);
    const pi3d::Weights weights(path);
    const Net net(weights);
    budget();
    // Decoded parameters fit, but the transient packed F16 input needs its own space.
    set_budget(co * sizeof(float));
    rejects("budget", [&] { net.param("linear.bias", {co}); });
    set_budget(co * (sizeof(float) + sizeof(std::uint16_t)));
    compare("packed bias", net.param("linear.bias", {co}), co, {bias.begin(), bias.end()});
    set_budget(0);
    rejects("shape", [&] { net.param("conv3.weight", {co, 3, 3, ci}); });
    rejects("dtype", [&] { net.param("index", {1}); });
    convolution(net, 1, Padding::zero);
    for (auto pad : {Padding::zero, Padding::replicate, Padding::reflect})
        convolution(net, 3, pad);
    convolution(net, 7, Padding::reflect);
    normalization(net);
    image_ops();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
