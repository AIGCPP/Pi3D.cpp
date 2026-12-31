#pragma once

#include "weights/weights.hpp"

#include <array>
#include <cstddef>
#include <vector>

namespace pi3d {
enum class Stage { structure, shape512, shape1024, texture };
constexpr int structure_tokens = 16 * 16 * 16, width = 1536, expansion = 8192;
constexpr int feature_width = 1024, blocks = 30;

struct Slot {
    std::size_t offset;
    template <class T = float> const T* get(const std::byte* base) const {
        return reinterpret_cast<const T*>(base + offset);
    }
};
struct Linear {
    Slot w, bias, scale;
    int in, out;
};
struct Pack {
    struct Entry {
        const Tensor* tensor;
        Slot slot;
    };
    std::vector<Entry> entries;
    std::size_t bytes = 0;
};
struct Block {
    Pack pack;
    Slot modulation, shift, gain, self_q, self_k, cross_q, cross_k;
    Linear qkv, self_out, q, kv, cross_out, project, up, down;
};
struct Model {
    Model(const Weights& file, Stage stage);
    const Weights& file;
    Stage stage;
    bool pixal;
    int context_tokens, channels, projection_width;
    Pack shared;
    Linear input, output, time_in, time_out, modulate;
    std::array<Block, blocks> layers{};
};
} // namespace pi3d
