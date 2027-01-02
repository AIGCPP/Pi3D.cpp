#include "geometry/geometry.hpp"
#include "kernels/ops.hpp"
#include "kernels/vae_ops.hpp"
#include "runtime/runtime.hpp"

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
constexpr std::array mlp_up{.5f, -.25f, 1.f,  -1.f, .125f, .5f,   -.25f, .75f,
                            1.f, .125f, -.5f, 1.f,  .5f,   -.75f, 1.f,   .5f};
constexpr std::array mlp_bias{.5f, -1.f, .625f, -.25f, .25f, .125f, -.375f, .375f};
constexpr std::array mlp_down{.5f,  -.25f, .25f,   .125f, -.375f, 1.f,   .5f,   -.125f,
                              -.5f, 1.f,   -.125f, .5f,   .25f,   -.25f, .125f, .25f};
constexpr int parent_width = 128, packed_width = 4 * parent_width;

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
    tensor("mlp.0.weight", {8, 2}, mlp_up);
    tensor("mlp.0.bias", {8}, mlp_bias);
    tensor("mlp.2.weight", {2, 8}, mlp_down);
    tensor("mlp.2.bias", {2}, linear_bias);

    std::vector<float> packed(packed_width * 27 * parent_width), bias(packed_width);
    for (int o = 0; o < packed_width; ++o) {
        const int bit = o / (parent_width / 2), channel = o % parent_width;
        packed[(o * 27 + 13) * parent_width + channel] = 1.f;
        packed[(o * 27 + bit) * parent_width + parent_width - 1 - channel] = -.5f;
        bias[o] = bit / 16.f;
    }
    tensor("expand.weight", {packed_width, 3, 3, 3, parent_width}, packed);
    tensor("expand.bias", {packed_width}, bias);
    tensor("last.conv1.weight", {packed_width, 3, 3, 3, parent_width}, packed);
    tensor("last.conv1.bias", {packed_width}, bias);
    constexpr int child = parent_width / 2;
    std::vector<float> kernel(child * 27 * child);
    for (int i = 0; i < static_cast<int>(kernel.size()); ++i)
        kernel[i] = float(i % 19 - 9) / 64;
    tensor("last.conv2.weight", {child, 3, 3, 3, child}, kernel);
    tensor("last.conv2.bias", {child}, std::span(bias).first(child));
    tensor("last.norm1.weight", {parent_width}, std::vector<float>(parent_width, 1.25f));
    tensor("last.norm1.bias", {parent_width}, std::vector<float>(parent_width, -.125f));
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

std::vector<int> neighborhood(const std::vector<Cell>& cells) {
    std::vector<int> map;
    for (auto [x, y, z] : cells)
        for (int a = x - 1; a <= x + 1; ++a)
            for (int b = y - 1; b <= y + 1; ++b)
                for (int c = z - 1; c <= z + 1; ++c) {
                    auto pos = std::find(cells.begin(), cells.end(), Cell{a, b, c});
                    map.push_back(pos == cells.end() ? -1 : static_cast<int>(pos - cells.begin()));
                }
    return map;
}

void convolution(const pi3d::Weights& weights, bool sparse) {
    std::vector<Cell> cells;
    std::vector<int> map;
    if (sparse) {
        cells = {{2, 1, 0}, {2, 0, 1}, {2, 1, 1}, {0, 1, 0}, {1, 1, 1},
                 {0, 2, 1}, {2, 2, 1}, {1, 0, 2}, {0, 1, 2}};
        map = neighborhood(cells);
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
    if (!sparse) return;
    result.reset();
    neighbors.reset();

    // Same nine children, now indexed through their coarse grid in decoder slot order.
    const std::vector<Cell> parents{{1, 0, 0}, {0, 0, 0}, {0, 1, 0}, {1, 1, 0}, {0, 0, 1}};
    const std::vector<int> slots{2, 4, 6, 10, 15, 20, 28, 33, 34};
    std::vector<int> offsets(8 * parents.size() + 1);
    for (int slot : slots)
        offsets[slot + 1] = 1;
    for (std::size_t i = 1; i < offsets.size(); ++i)
        offsets[i] += offsets[i - 1];
    auto coarse = upload(ops, neighborhood(parents));
    auto codes = upload(ops, slots);
    auto prefix = upload(ops, offsets);
    const VaeOps::Refinement children{codes.get(), prefix.get()};
    auto refined = ops.refine_map(rows, coarse.get(), children);
    std::vector<int> actual(map.size());
    check(cudaMemcpy(actual.data(), refined.get(), actual.size() * sizeof(int), cudaMemcpyDeviceToHost));
    if (actual != map) throw std::runtime_error("refined map disagrees with child coordinates");
    refined.reset();
    auto direct = ops.conv(name, input.get(), rows, ci, co, 0, coarse.get(), {}, children);
    compare("on-demand child convolution", direct.get(), expected);
}

void compact_convolution(const pi3d::Weights& weights) {
    constexpr int rows = 257, channels = parent_width / 2, tile = 16;
    constexpr std::array masks{0xff, 0x00, 0x80, 0x55};
    std::vector<float> x(rows * parent_width);
    for (int i = 0; i < rows * parent_width; ++i)
        x[i] = (i * 17 % 127 - 63) / 64.f;
    std::vector<int> map(rows * 27), offsets{0};
    std::vector<double> expected;
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < 27; ++k)
            map[r * 27 + k] = (r + k) % 5 ? (r * 71 + k * 13) % rows : -1;
        map[r * 27 + 13] = r;
        // The first tile emits nothing; the second emits every slot.
        const int mask = r < tile ? 0 : r < 2 * tile ? 0xff : masks[r % masks.size()];
        for (int bit = 0; bit < 8; ++bit) {
            const bool keep = mask & (1 << bit);
            offsets.push_back(offsets.back() + keep);
            if (!keep) continue;
            const int neighbor = map[r * 27 + bit];
            for (int c = 0; c < channels; ++c) {
                const int j = (bit % 2) * channels + c;
                double value = x[r * parent_width + j] + bit / 16.;
                if (neighbor >= 0) value -= .5 * x[(neighbor + 1) * parent_width - 1 - j];
                expected.push_back(value);
            }
        }
    }
    // Only the selected children and 16 patch/output pairs fit. The tail is one full parent.
    const auto fixed = x.size() + expected.size() + packed_width * (27 * parent_width + 1);
    const auto scratch = tile * (27 * parent_width + packed_width);
    VaeOps ops(weights, (fixed + scratch) * sizeof(float) + (map.size() + offsets.size()) * sizeof(int));
    auto input = upload(ops, x);
    auto neighbors = upload(ops, map);
    auto prefix = upload(ops, offsets);
    auto y = ops.conv("expand", input.get(), rows, parent_width, packed_width, 0, neighbors.get(),
                      {offsets.back(), prefix.get()});
    compare("compact convolution", y.get(), expected);
}

void streamed_convolution(const pi3d::Weights& weights) {
    constexpr int mib = 1 << 20, tile = 96 * mib / (27 * parent_width * sizeof(float));
    constexpr int rows = 3 * tile + 17;
    std::vector<float> x(rows * parent_width);
    std::mt19937 rng(17);
    for (float& v : x)
        v = static_cast<float>(rng()) / rng.max() - .5f;

    // Leave holes in both grids. Several taps share a parent at the other end of the input.
    std::vector<int> slots, offsets{0};
    for (int slot = 0; static_cast<int>(slots.size()) < rows; ++slot) {
        if (slot % 5 != 1) slots.push_back(slot);
        offsets.push_back(static_cast<int>(slots.size()));
    }
    const int parents = slots.back() / 8 + 1;
    offsets.resize(parents * 8 + 1, rows);
    std::vector<int> map(parents * 27, -1);
    for (int p = 0; p < parents; ++p) {
        for (int k = 0; k < 27; ++k)
            if ((p + k) % 5) map[p * 27 + k] = (parents - 1 - p + k / 9) % parents;
        map[p * 27 + 13] = p;
    }

    // The second tile emits nothing. The third and the tail start at different nonzero scan offsets.
    constexpr std::array masks{0x82, 0x00, 0xff, 0x19, 0x20};
    std::vector<int> scan{0};
    for (int r = 0; r < rows; ++r) {
        const int mask = r / tile == 1 ? 0 : masks[r % masks.size()];
        for (int bit = 0; bit < 8; ++bit)
            scan.push_back(scan.back() + ((mask >> bit) & 1));
    }

    // Fit the full 96 MiB patch tile even with the resident input and output of the reference.
    VaeOps ops(weights, 256 * mib);
    auto coarse = upload(ops, map), codes = upload(ops, slots), prefix = upload(ops, offsets);
    const VaeOps::Refinement children{codes.get(), prefix.get()};
    auto direct = ops.refine_map(rows, coarse.get(), children);
    auto selected = upload(ops, scan);
    for (bool compact : {true, false}) {
        const VaeOps::Selection keep = compact ? VaeOps::Selection{scan.back(), selected.get()}
                                               : VaeOps::Selection{};
        const int count = compact ? keep.rows : rows, width = compact ? packed_width / 8 : packed_width;
        std::vector<std::uint32_t> expected(count * width);
        {
            auto input = upload(ops, x);
            auto y = ops.conv("expand", input.get(), rows, parent_width, packed_width, 0, direct.get(), keep);
            check(cudaMemcpy(expected.data(), y.get(), expected.size() * sizeof(float), cudaMemcpyDeviceToHost));
        }
        for (bool implicit : {false, true}) {
            std::vector<std::uint32_t> actual(expected.size());
            int next = 0;
            auto emit = [&](int first, int n, float* block) {
                if (first != next || n <= 0 || n > count - next)
                    throw std::runtime_error("streamed convolution emitted an invalid row range");
                check(cudaMemcpy(actual.data() + first * width, block, n * width * sizeof(float),
                                 cudaMemcpyDeviceToHost));
                next += n;
            };
            auto run = [&] {
                ops.stream_conv("expand", x.data(), rows, parent_width, packed_width,
                                implicit ? coarse.get() : direct.get(), keep,
                                implicit ? children : VaeOps::Refinement{}, emit);
            };
            if (compact && !implicit) {
                // Enough for weights but not a full patch tile. Do not silently shrink the GEMM.
                auto held = ops.allocate<std::byte>(192 * mib);
                try {
                    run();
                    throw std::logic_error("streamed convolution exceeded the device budget");
                } catch (const pi3d::BudgetExceeded&) {
                }
            }
            run();
            if (next != count || actual != expected)
                throw std::runtime_error("streamed convolution differs from resident convolution");
        }
    }
}

void streamed_final(const pi3d::Weights& weights) {
    const int tile = static_cast<int>(VaeOps::patch_rows(parent_width)), rows = 2 * tile + 5;
    constexpr int width = parent_width / 2;
    std::vector<int> map(rows * 27, -1), offsets{0}, slots;
    std::vector<float> x(rows * parent_width);
    for (int i = 0; i < rows * parent_width; ++i)
        x[i] = float(i * 13 % 67 - 33) / 32;
    for (int p = 0; p < rows; ++p) {
        // The first and last parents touch across the empty middle page.
        map[p * 27 + 13] = p;
        map[p * 27 + 4] = (p + rows - 1) % rows;
        map[p * 27 + 22] = (p + 1) % rows;
        for (int bit = 0; bit < 8; ++bit) {
            if (p / tile != 1 && (p + bit) % 3 != 1) slots.push_back(p * 8 + bit);
            offsets.push_back(static_cast<int>(slots.size()));
        }
    }
    const int count = offsets.back();
    VaeOps ops(weights, 512u << 20);
    auto neighbors = upload(ops, map), codes = upload(ops, slots), prefix = upload(ops, offsets);
    VaeOps::Refinement children{codes.get(), prefix.get()};
    std::vector<std::uint32_t> expected(count * width), actual(count * width);
    {
        auto input = upload(ops, x);
        ops.norm("last.norm1", input.get(), rows, parent_width, 1e-6f, true);
        auto hidden = ops.conv("last.conv1", input.get(), rows, parent_width, packed_width, 0,
                               neighbors.get(), {count, prefix.get()});
        ops.norm("", hidden.get(), count, width, 1e-6f, true);
        auto y = ops.conv("last.conv2", hidden.get(), count, width, width, 0, neighbors.get(), {}, children);
        check(cudaMemcpy(expected.data(), y.get(), expected.size() * sizeof(float), cudaMemcpyDeviceToHost));
    }
    ops.stream_final("last", x.data(), rows, parent_width, count, neighbors.get(), children,
                     [&](int first, int n, float* data) {
                         check(cudaMemcpy(actual.data() + first * width, data, n * width * sizeof(float),
                                          cudaMemcpyDeviceToHost));
                     });
    if (actual != expected) throw std::runtime_error("cached child features changed convolution output");
}

void residual_mlp(const pi3d::Weights& weights) {
    constexpr int tile = 16384, rows = 2 * tile + 1;
    std::vector<float> x(2 * rows), residual(2 * rows);
    for (int i = 0; i < 2 * rows; ++i) {
        x[i] = (i * 3 % 37 - 18) / 16.f;
        residual[i] = (i * 7 % 23 - 11) / 8.f;
    }
    std::vector<double> expected(residual.begin(), residual.end());
    const auto params = mlp_up.size() + mlp_bias.size() + mlp_down.size() + linear_bias.size();
    const auto budget = (x.size() + residual.size() + params + tile * (8 + 2)) * sizeof(float);
    VaeOps ops(weights, budget);
    auto input = upload(ops, x);
    auto dst = upload(ops, residual);
    auto run = [&] { ops.residual_mlp("mlp", input.get(), dst.get(), rows, 2); };
    auto held = ops.allocate<std::byte>(1);
    try {
        run();
        throw std::logic_error("MLP exceeded the device budget");
    } catch (const std::runtime_error& e) {
        const std::string message = e.what();
        if (message.find("budget") == std::string::npos ||
            message.find(std::to_string(budget)) == std::string::npos)
            throw;
    }
    compare("residual on budget failure", dst.get(), expected);
    held.reset();
    run();
    for (int r = 0; r < rows; ++r) {
        for (int o = 0; o < 2; ++o) {
            double sum = linear_bias[o];
            for (int h = 0; h < 8; ++h) {
                const double a = mlp_bias[h] + mlp_up[2 * h] * x[2 * r] + mlp_up[2 * h + 1] * x[2 * r + 1];
                sum += mlp_down[o * 8 + h] * a / (1. + std::exp(-a));
            }
            expected[2 * r + o] += sum;
        }
    }
    compare("residual MLP", dst.get(), expected);
}

void short_rows(const pi3d::Weights& weights) {
    VaeOps ops(weights, 0);
    for (const int width : {31, 33, 64, 128, 255, 257}) {
        std::vector<float> values(width * 3);
        std::vector<double> expected;
        for (int row = 0; row < 3; ++row) {
            auto* x = values.data() + row * width;
            double sum = 0, squares = 0;
            for (int i = 0; i < width; ++i) {
                x[i] = row == 0 ? 1.f : float((i * 3 % 19) - 9) * .125f;
                if (row == 2 && i == width - 1) x[i] = 4.f;
                sum += x[i];
                squares += x[i] * x[i];
            }
            const double mean = sum / width;
            const double deviation = std::sqrt(squares / width - mean * mean + 1e-6);
            for (int i = 0; i < width; ++i) {
                const double z = (x[i] - mean) / deviation;
                expected.push_back(z / (1. + std::exp(-z)));
            }
        }
        auto input = upload(ops, values);
        ops.norm("", input.get(), 3, width, 1e-6f, true);
        compare("SiLU after normalization", input.get(), expected);
    }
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
    compact_convolution(weights);
    streamed_convolution(weights);
    streamed_final(weights);
    residual_mlp(weights);
    short_rows(weights);
    affine(weights);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
