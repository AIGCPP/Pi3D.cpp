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
// 1024² HWC RGB on black, fill is the subject's fraction of the longer side.
std::vector<float> crop_subject(const Image& image, std::span<const float> logits, double fill = 1.0 / 1.1);
std::vector<float> lanczos(std::span<const float> rgb, int width, int height, int side);
} // namespace pi3d
