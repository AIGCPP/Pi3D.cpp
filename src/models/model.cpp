#include "model.hpp"

#include <stdexcept>
#include <string>

namespace pi3d {
namespace {
// All shapes come from the architecture, never from arithmetic on untrusted file dimensions.
class Layout {
    const Weights& file;
    Pack& pack;
    std::string root;

  public:
    Layout(const Weights& file, Pack& pack, const std::string& prefix)
        : file(file), pack(pack), root(prefix) {}

    Slot take(const std::string& key, const std::vector<std::size_t>& shape, const char* type = "BF16") {
        const auto& tensor = file.at(root + key);
        if (tensor.dtype != type || tensor.shape != shape)
            throw std::runtime_error("unexpected dtype or shape for " + root + key);
        const Slot slot{pack.bytes};
        // BF16 parameters are used in FP32, unlike the much larger INT8 matrices.
        const auto bytes = tensor.bytes * (tensor.dtype == "BF16" ? 2 : 1);
        pack.bytes += (bytes + 255) & ~std::size_t(255);
        pack.entries.push_back({&tensor, slot});
        return slot;
    }

    Linear matrix(const std::string& key, int in, int out, bool quantized = true) {
        const std::size_t n = out;
        const auto w = take(key + ".weight", {n, std::size_t(in)}, quantized ? "I8" : "BF16");
        const auto b = take(key + ".bias", {n});
        Slot scale{};
        if (quantized) {
            file.require_convrot(root + key);
            scale = take(key + ".weight_scale", {n, 1}, "F32");
        }
        return {w, b, scale, in, out};
    }
};
} // namespace

Model::Model(const Weights& file, Stage stage) : file(file), stage(stage) {
    const bool structure = stage == Stage::structure;
    const std::string prefix = structure                  ? "model.structure_model."
                               : stage == Stage::shape512 ? "model.img2shape_512."
                               : stage == Stage::texture  ? "model.shape2txt."
                                                          : "model.img2shape.";
    pixal = file.contains("model.structure_model.blocks.0.cross_attn.proj_linear.weight");
    if (pixal != file.contains(prefix + "blocks.0.cross_attn.proj_linear.weight"))
        throw std::runtime_error("inconsistent projection heads: " + prefix);
    channels = structure ? 8 : 32;
    projection_width = structure ? feature_width : 2 * feature_width;
    context_tokens = pixal ? 5 : (stage == Stage::shape1024 || stage == Stage::texture ? 4101 : 1029);
    Layout global(file, shared, prefix);
    input = global.matrix("input_layer", stage == Stage::texture ? 2 * channels : channels, width, false);
    output = global.matrix("out_layer", width, channels, false);
    time_in = global.matrix("t_embedder.mlp.0", 256, width, false);
    time_out = global.matrix("t_embedder.mlp.2", width, width, false);
    modulate = global.matrix("adaLN_modulation.1", width, 6 * width, false);
    const std::string cross = pixal ? "cross_attn.cross_attn_block." : "cross_attn.";
    for (int i = 0; i < blocks; ++i) {
        auto& b = layers[i];
        Layout l(file, b.pack, prefix + "blocks." + std::to_string(i) + ".");
        b.modulation = l.take("modulation", {6 * width});
        b.shift = l.take("norm2.bias", {width});
        b.gain = l.take("norm2.weight", {width});
        b.self_q = l.take("self_attn.q_rms_norm.gamma", {12, 128});
        b.self_k = l.take("self_attn.k_rms_norm.gamma", {12, 128});
        b.cross_q = l.take(cross + "q_rms_norm.gamma", {12, 128});
        b.cross_k = l.take(cross + "k_rms_norm.gamma", {12, 128});
        b.qkv = l.matrix("self_attn.to_qkv", width, 3 * width);
        b.self_out = l.matrix("self_attn.to_out", width, width);
        b.q = l.matrix(cross + "to_q", width, width);
        b.kv = l.matrix(cross + "to_kv", feature_width, 2 * width);
        b.cross_out = l.matrix(cross + "to_out", width, width);
        if (pixal) b.project = l.matrix("cross_attn.proj_linear", projection_width, width);
        b.up = l.matrix("mlp.mlp.0", width, expansion);
        b.down = l.matrix("mlp.mlp.2", expansion, width);
    }
    if (file.contains(prefix + "blocks.30.modulation"))
        throw std::runtime_error("unsupported flow network depth: " + prefix);
}
} // namespace pi3d
