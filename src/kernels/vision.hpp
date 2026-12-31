#pragma once

#include "ops.hpp"
#include "weights/weights.hpp"

#include <array>
#include <initializer_list>
#include <span>
#include <utility>

namespace pi3d::vision {
void set_budget(std::size_t bytes);
// A map is device FP32, square HWC or a row-major token matrix. Channels are contiguous.
struct Map {
    int rows = 0, channels = 0;
    Map() = default;
    Map(int rows, int channels);
    Map(Map&& other) noexcept;
    Map& operator=(Map&& other) noexcept;
    ~Map();
    float* data() const { return ptr; }
    std::size_t size() const { return std::size_t(rows) * channels; }
    int side() const;
    std::vector<float> host() const;

  private:
    float* ptr = nullptr;
};
Map upload(std::span<const float> data, int rows, int channels);

enum class Padding { zero, replicate, reflect };
enum class Activation { relu, silu, gelu, sigmoid };
void activate(Map& x, Activation mode);
Map resize(const Map& image, int side, bool align_corners = false); // bilinear
Map concat(std::initializer_list<const Map*> maps);

struct Net {
    const Weights& file;
    cublasHandle_t handle{};
    explicit Net(const Weights& file);
    Net(const Net&) = delete;
    ~Net();
    // Reads F16/F32/BF16. Flattens leading dimensions, last dimension is contiguous.
    Map param(const std::string& key, const std::vector<std::size_t>& shape) const;
    Map linear(const std::string& name, const Map& x, int out, bool bias = true) const;
    // OIHW; stride 1, padding = kernel/2. Keys omit .weight/.bias.
    Map conv(const std::string& name, const Map& x, int out, int kernel, Padding pad = Padding::zero,
             bool bias = true) const;
    void group_norm(const std::string& name, Map& x, int groups, float eps = 1e-5f) const;
    void layer_norm(const std::string& name, Map& x, float eps = 1e-5f) const;
};

using Pyramid = std::array<Map, 4>;
Pyramid swin(const Net& net, const Map& normalized);
Map foreground(const Net& net, const Map& normalized); // logits at 1024²
Map dino2(const Net& net, const Map& composite);       // MoGe 60² fused patch features
Map dino3(const Net& net, const Map& composite);       // 5 prefix tokens followed by patches
float moge_fov(const Net& net, const Map& composite);  // horizontal radians
using UV = std::array<float, 2>;
// NDC [-1,1] grid_sample coordinates; compute only the requested high-resolution rows.
std::vector<float> naf(const Net& net, const Map& composite, const Map& dino, int output_side,
                       std::span<const UV> grid);
} // namespace pi3d::vision
