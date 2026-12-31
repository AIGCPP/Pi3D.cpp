#pragma once

#include <filesystem>
#include <span>
#include <vector>

namespace pi3d {
struct Image {
    int width, height;
    std::vector<float> rgb;   // HWC, sRGB [0,1]
    std::vector<float> alpha; // empty if opaque
};
Image load_image(const std::filesystem::path& path);
std::vector<float> mask_input(const Image& image); // normalized 1024² HWC input to BiRefNet
std::vector<float> crop_subject(const Image& image, std::span<const float> logits); // 1024² HWC RGB on black
std::vector<float> lanczos(std::span<const float> rgb, int width, int height, int side);
} // namespace pi3d
