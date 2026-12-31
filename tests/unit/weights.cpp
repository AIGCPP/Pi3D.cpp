#include "weights/weights.hpp"

#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>

#include <nlohmann/json.hpp>

namespace {
namespace fs = std::filesystem;
using pi3d::Weights;
using pi3d::write_f32;

struct TempDir {
    fs::path path;
    TempDir() {
        std::random_device rng;
        do {
            path = fs::temp_directory_path() / ("pi3d-weights-" + std::to_string(rng()));
        } while (!fs::create_directory(path));
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void check(bool condition, std::string_view message) {
    if (!condition) throw std::runtime_error(std::string(message));
}

void rejects(auto action, std::string_view message) {
    try {
        action();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("unexpectedly accepted: " + std::string(message));
}

void fixture(const fs::path& path, std::string_view header, std::string_view data = {}) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    const std::uint64_t n = header.size();
    out.write(reinterpret_cast<const char*>(&n), sizeof(n));
    out << header << data;
    out.close();
}

void round_trip(const fs::path& path) {
    const std::array values{0.25f, -2.0f, 7.0f, 1.0f};
    write_f32(path, "velocity", {2, 2}, values);
    rejects([&] { write_f32(path, "other", {4}, values); }, "overwrite");
    const Weights weights(path);
    check(weights.contains("velocity") && !weights.contains("other"), "wrong output tensor");
    const auto& t = weights.at("velocity");
    check(t.dtype == "F32" && t.shape == std::vector<std::size_t>{2, 2} && t.bytes == 16,
          "wrong F32 metadata");
    std::array<float, 4> result{};
    rejects([&] { weights.read(t, result.data(), 4); }, "short destination");
    rejects([&] { weights.read(t, nullptr, 16); }, "null destination");
    rejects([&] { weights.at("other"); }, "missing tensor");
    weights.read(t, result.data(), sizeof(result));
    check(result == values, "F32 values changed");
    fs::resize_file(path, fs::file_size(path) - 1);
    rejects([&] { weights.read(t, result.data(), sizeof(result)); }, "truncated after open");

    const auto bad = path.parent_path() / "bad-output";
    rejects([&] { write_f32(bad, "x", {2}, values); }, "mismatched shape");
    rejects([&] { write_f32(bad, "x", {std::numeric_limits<std::size_t>::max(), 2}, values); },
            "overflowing shape");
    rejects([&] { write_f32(bad, "__metadata__", {4}, values); }, "reserved name");
    check(!fs::exists(bad), "invalid output left a file");
}

void read_ranges(const fs::path& path) {
    fixture(path, R"({"a":{"dtype":"I8","shape":[2],"data_offsets":[1,3]},
                       "z":{"dtype":"U8","shape":[],"data_offsets":[0,1]},
                       "empty":{"dtype":"BF16","shape":[0,2],"data_offsets":[1,1]},
                       "__metadata__":{"format":"pt"}})",
            "abc");
    Weights weights(path);
    check(weights.preload(2) == 2, "preload exceeded budget");
    char pair[2], scalar;
    weights.read(weights.at("a"), pair, 2);
    weights.read(weights.at("z"), &scalar, 1);
    weights.read(weights.at("empty"), nullptr, 0);
    check(std::string_view(pair, 2) == "bc" && scalar == 'a' && !weights.contains("__metadata__"),
          "out-of-order tensor data");
    check(weights.preload(20) == 3, "preload past end of data");
    weights.release();
    weights.read(weights.at("a"), pair, 2);
    check(weights.cached() == 0 && std::string_view(pair, 2) == "bc", "release invalidated weight access");
}

void malformed(const fs::path& path) {
    auto invalid = [&](std::string_view header, std::string_view data = "x") {
        fixture(path, header, data);
        rejects([&] { (void)Weights(path); }, header);
    };
    invalid(
        R"({"x":{"dtype":"I8","shape":[1],"data_offsets":[0,1]},"x":{"dtype":"I8","shape":[1],"data_offsets":[0,1]}})");
    invalid(R"({"x":{"dtype":"F32","dtype":"I8","shape":[1],"data_offsets":[0,1]}})");
    invalid(R"({"x":{"dtype":"X8","shape":[1],"data_offsets":[0,1]}})");
    invalid(R"({"x":{"dtype":"F32","shape":[1],"data_offsets":[0,1]}})");
    invalid(R"({"x":{"dtype":"I8","shape":[1.0],"data_offsets":[0,1]}})");
    invalid(
        R"({"x":{"dtype":"I8","shape":[18446744073709551615,18446744073709551615],"data_offsets":[0,1]}})");
    invalid(R"({"x":{"dtype":"I8","shape":[1],"data_offsets":[-1,0]}})");
    invalid(R"({"x":{"dtype":"I8","shape":[1],"data_offsets":[1,0]}})");
    invalid(R"({"x":{"dtype":"I8","shape":[1],"data_offsets":[1,2]}})", "xx");
    invalid(
        R"({"x":{"dtype":"I8","shape":[1],"data_offsets":[0,1]},"y":{"dtype":"I8","shape":[1],"data_offsets":[0,1]}})");
    invalid(R"({"x":{"dtype":"I8","shape":[2],"data_offsets":[0,2]}})");
    invalid(R"({"__metadata__":{"format":0}})", "");
    invalid("{}");
    fixture(path, "{}");
    fs::resize_file(path, 9);
    rejects([&] { (void)Weights(path); }, "truncated header");
}

void quantization(const fs::path& path) {
    auto require = [&](const std::string& data, const char* dtype = "U8") {
        const nlohmann::json header = {
            {"w.comfy_quant",
             {{"dtype", dtype}, {"shape", {data.size()}}, {"data_offsets", {0, data.size()}}}}};
        fixture(path, header.dump(), data);
        Weights(path).require_convrot("w");
    };
    const std::string valid = R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})";
    require(valid);
    rejects([&] { require(valid, "I8"); }, "signed quant metadata");
    rejects([&] { require(valid + '\0' + "junk"); }, "hidden quant metadata suffix");
    rejects([&] { require(R"({"format":"int8_tensorwise","convrot":1,"convrot_groupsize":256})"); },
            "numeric rotation flag");
    rejects([&] { require(R"({"format":"int8_tensorwise","convrot":false,"convrot_groupsize":256})"); },
            "no rotation");
    rejects([&] { require(R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":128})"); },
            "wrong group size");
    rejects([&] { require(R"({"format":"fp8","convrot":true,"convrot_groupsize":256})"); }, "wrong format");
}
} // namespace

int main() try {
    const TempDir temp;
    round_trip(temp.path / "out.safetensors");
    read_ranges(temp.path / "ranges.safetensors");
    malformed(temp.path / "bad.safetensors");
    quantization(temp.path / "quant.safetensors");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
