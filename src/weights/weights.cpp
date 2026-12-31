#include "weights.hpp"
#include "runtime/runtime.hpp"
#include <cstring>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <utility>

#include <nlohmann/json.hpp>

namespace pi3d {
namespace {
using nlohmann::json;

static_assert(std::endian::native == std::endian::little && sizeof(std::size_t) == 8);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
constexpr std::size_t max_header = 100'000'000;

json parse_object(std::string_view text) {
    if (text.find('\0') != text.npos) throw std::runtime_error("NUL in JSON");
    // The DOM merges duplicate keys. Count keys before the merge, per object.
    std::vector<std::size_t> counts;
    using Event = json::parse_event_t;
    auto result = json::parse(text, [&](int depth, Event event, const json& value) {
        if (depth > 3) throw std::runtime_error("Excessive nesting in tensor metadata");
        if (event == Event::object_start) counts.push_back(0);
        if (event == Event::key) ++counts.back();
        if (event == Event::object_end) {
            if (counts.back() != value.size()) throw std::runtime_error("Duplicate JSON key");
            counts.pop_back();
        }
        return true;
    });
    if (!result.is_object()) throw std::runtime_error("Expected a JSON object");
    return result;
}

std::size_t index(const json& value) {
    if (!value.is_number_unsigned()) throw std::runtime_error("Expected unsigned tensor dimension or offset");
    return value.get<std::size_t>();
}

std::size_t tensor_bytes(std::string_view dtype, const std::vector<std::size_t>& shape) {
    static constexpr std::pair<std::string_view, std::size_t> widths[] = {
        {"F4", 4},      {"F6_E2M3", 6}, {"F6_E3M2", 6}, {"BOOL", 8},        {"U8", 8},          {"I8", 8},
        {"F8_E4M3", 8}, {"F8_E5M2", 8}, {"F8_E8M0", 8}, {"F8_E4M3FNUZ", 8}, {"F8_E5M2FNUZ", 8}, {"I16", 16},
        {"U16", 16},    {"F16", 16},    {"BF16", 16},   {"I32", 32},        {"U32", 32},        {"F32", 32},
        {"F64", 64},    {"I64", 64},    {"U64", 64},    {"C64", 64},
    };
    for (const auto& [type, width] : widths) {
        if (type != dtype) continue;
        std::size_t bits = width;
        for (auto dim : shape) {
            if (dim && bits > std::numeric_limits<std::size_t>::max() / dim)
                throw std::runtime_error("Tensor size overflow");
            bits *= dim;
        }
        if (bits % 8) throw std::runtime_error("Tensor is not byte-aligned");
        return bits / 8;
    }
    throw std::runtime_error("Unknown tensor dtype: " + std::string(dtype));
}
} // namespace

Weights::Weights(const std::filesystem::path& path) {
    if (!std::filesystem::is_regular_file(path))
        throw std::runtime_error("Expected a regular file: " + path.string());
    file_.rdbuf()->pubsetbuf(nullptr, 0);
    file_.open(path, std::ios::binary | std::ios::ate);
    if (!file_)
        throw std::system_error(errno ? errno : EIO, std::generic_category(), "Cannot open " + path.string());
    const std::streamoff length = file_.tellg();
    std::uint64_t n;
    if (length < 8 || !file_.seekg(0).read(reinterpret_cast<char*>(&n), sizeof(n)) || n == 0 ||
        n > max_header || n > static_cast<std::size_t>(length - 8))
        throw std::runtime_error("Invalid safetensors header length: " + path.string());
    data_start_ = sizeof(n) + n;
    data_bytes_ = static_cast<std::size_t>(length) - data_start_;
    std::string text(n, '\0');
    if (!file_.read(text.data(), static_cast<std::streamsize>(n)) || text.front() != '{')
        throw std::runtime_error("Invalid safetensors header: " + path.string());

    const auto header = parse_object(text);
    std::vector<std::pair<std::size_t, std::size_t>> ranges;
    ranges.reserve(header.size());
    tensors_.reserve(header.size());
    for (const auto& [name, entry] : header.items()) {
        if (name == "__metadata__") {
            if (!entry.is_object() ||
                !std::all_of(entry.begin(), entry.end(), [](const json& v) { return v.is_string(); }))
                throw std::runtime_error("Expected string-to-string safetensors metadata");
            continue;
        }
        const auto& shape = entry.at("shape");
        const auto& offsets = entry.at("data_offsets");
        if (entry.size() != 3 || !shape.is_array() || !offsets.is_array() || offsets.size() != 2)
            throw std::runtime_error("Invalid tensor descriptor: " + name);
        auto& tensor = tensors_[name];
        tensor.dtype = entry.at("dtype").get<std::string>();
        tensor.shape.reserve(shape.size());
        for (const auto& dim : shape)
            tensor.shape.push_back(index(dim));
        tensor.bytes = tensor_bytes(tensor.dtype, tensor.shape);
        tensor.offset = index(offsets[0]);
        const auto end = index(offsets[1]);
        if (end > data_bytes_ || end < tensor.offset || end - tensor.offset != tensor.bytes)
            throw std::runtime_error("Invalid tensor byte range: " + name);
        ranges.emplace_back(tensor.offset, end);
    }
    std::sort(ranges.begin(), ranges.end());
    std::size_t next = 0;
    for (const auto& [begin, end] : ranges) {
        if (begin != next) throw std::runtime_error("Gap or overlap in safetensors data");
        next = end;
    }
    if (next != data_bytes_) throw std::runtime_error("Trailing safetensors data");
}

bool Weights::contains(const std::string& name) const {
    return tensors_.contains(name);
}

const Tensor& Weights::at(const std::string& name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("Missing tensor: " + name);
    return it->second;
}

std::size_t Weights::preload(std::size_t bytes) {
    const auto size = std::min(bytes, data_bytes_);
    if (size == cached_) return size;
    release();
    if (!size) return 0;
    auto cache = std::make_unique_for_overwrite<std::byte[]>(size);
    file_.seekg(static_cast<std::streamoff>(data_start_));
    for (std::size_t i = 0; i < size;) {
        checkpoint();
        const auto n = std::min(size - i, std::size_t(4) << 20);
        if (!file_.read(reinterpret_cast<char*>(cache.get() + i), static_cast<std::streamsize>(n)))
            throw std::system_error(EIO, std::generic_category(), "Failed to preload tensor data");
        i += n;
    }
    checkpoint();
    prefix_ = std::move(cache);
    return cached_ = size;
}

void Weights::read(const Tensor& tensor, void* dst, std::size_t bytes) const {
    if (bytes != tensor.bytes || tensor.offset > data_bytes_ || bytes > data_bytes_ - tensor.offset ||
        (bytes && !dst))
        throw std::runtime_error("Invalid tensor read");
    if (!bytes) return;
    const auto hit = tensor.offset < cached_ ? std::min(cached_ - tensor.offset, bytes) : 0;
    if (hit) std::memcpy(dst, prefix_.get() + tensor.offset, hit);
    if (hit == bytes) return;
    file_.seekg(static_cast<std::streamoff>(data_start_ + tensor.offset + hit));
    if (!file_.read(static_cast<char*>(dst) + hit, static_cast<std::streamsize>(bytes - hit)))
        throw std::system_error(EIO, std::generic_category(), "Failed to read tensor data");
}

void Weights::require_convrot(const std::string& prefix) const {
    const auto& t = at(prefix + ".comfy_quant");
    if (t.dtype != "U8" || t.shape.size() != 1 || t.bytes > 65536)
        throw std::runtime_error("Invalid quantization metadata tensor: " + prefix);
    std::string text(t.bytes, '\0');
    read(t, text.data(), text.size());
    const auto q = parse_object(text);
    if (q.at("format") != "int8_tensorwise" || !q.at("convrot").get<bool>() ||
        !q.at("convrot_groupsize").is_number_unsigned() || q.at("convrot_groupsize") != 256)
        throw std::runtime_error("Expected tensorwise INT8 ConvRot group size 256: " + prefix);
}

void write_f32(const std::filesystem::path& path, const std::string& name,
               const std::vector<std::size_t>& shape, std::span<const float> values) {
    if (name == "__metadata__" || tensor_bytes("F32", shape) != values.size_bytes())
        throw std::runtime_error("Invalid F32 output name or shape");
    const json header = {
        {name, {{"dtype", "F32"}, {"shape", shape}, {"data_offsets", {0, values.size_bytes()}}}}};
    auto text = header.dump();
    text.append((8 - text.size() % 8) % 8, ' ');
    const std::uint64_t n = text.size();
    if (n > max_header) throw std::runtime_error("Output header too large");

    auto* out = std::fopen(path.c_str(), "wbx");
    if (!out) throw std::system_error(errno, std::generic_category(), path.string());
    const bool ok =
        std::fwrite(&n, sizeof(n), 1, out) == 1 &&
        std::fwrite(text.data(), 1, text.size(), out) == text.size() &&
        (values.empty() || std::fwrite(values.data(), sizeof(float), values.size(), out) == values.size());
    if (std::fclose(out) != 0 || !ok) {
        std::filesystem::remove(path);
        throw std::runtime_error("Failed to write " + path.string());
    }
}

} // namespace pi3d
