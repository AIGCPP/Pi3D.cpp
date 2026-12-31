#include "pipeline/image.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>

#include <png.h>
#include <turbojpeg.h>

namespace {
namespace fs = std::filesystem;
using namespace pi3d;
using Byte = unsigned char;

struct TempDir {
    fs::path path;
    TempDir() {
        std::random_device rng;
        do {
            path = fs::temp_directory_path() / ("pi3d-image-" + std::to_string(rng()));
        } while (!fs::create_directory(path));
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void rejects(auto action, const char* message) {
    try {
        action();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error(message);
}

void png(const fs::path& file, int width, int height, int format, std::span<const Byte> pixels) {
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    image.width = width;
    image.height = height;
    image.format = format;
    require(pixels.size() == PNG_IMAGE_SIZE(image), "Wrong PNG fixture size");
    require(png_image_write_to_file(&image, file.c_str(), 0, pixels.data(), 0, nullptr), image.message);
}

void jpeg(const fs::path& file, int width, int height) {
    std::vector<Byte> input(3 * width * height);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            input[3 * (y * width + x) + (y < 16 ? 0 : 2)] = 255;
    const std::unique_ptr<void, decltype(&tj3Destroy)> encoder(tj3Init(TJINIT_COMPRESS), tj3Destroy);
    require(encoder && !tj3Set(encoder.get(), TJPARAM_QUALITY, 100) &&
                !tj3Set(encoder.get(), TJPARAM_SUBSAMP, TJSAMP_444),
            "JPEG encoder setup");
    Byte* data = nullptr;
    std::size_t size = 0;
    const int result = tj3Compress8(encoder.get(), input.data(), width, 0, height, TJPF_RGB, &data, &size);
    const std::unique_ptr<Byte, decltype(&tj3Free)> cleanup(data, tj3Free);
    require(!result, "JPEG encode");
    std::ofstream out(file, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.write(reinterpret_cast<const char*>(data), size);
    out.close();
}

void formats_and_bounds(const fs::path& file) {
    jpeg(file, 32, 48);
    const auto image = load_image(file);
    require(image.width == 32 && image.height == 48 && image.alpha.empty(), "JPEG dimensions/opacity");
    require(image.rgb[0] > .98f && image.rgb[1] < .02f && image.rgb[2] < .02f && image.rgb.back() > .98f,
            "JPEG HWC order and range");
    fs::resize_file(file, fs::file_size(file) - 2);
    rejects([&] { load_image(file); }, "Truncated JPEG accepted");
    jpeg(file, 31, 32);
    rejects([&] { load_image(file); }, "Short JPEG edge accepted");

    png(file, 32, 32, PNG_FORMAT_RGBA, std::vector<Byte>(4 * 32 * 32, 255));
    require(load_image(file).alpha.empty(), "Opaque RGBA bypasses segmentation");
    png(file, 32, 8192, PNG_FORMAT_RGB, std::vector<Byte>(3 * 32 * 8192, 17));
    const auto portrait = load_image(file);
    require(portrait.height == 8192 && portrait.alpha.empty() && portrait.rgb.back() == 17 / 255.f,
            "Boundary-size RGB PNG");
    png(file, 32, 8193, PNG_FORMAT_GRAY, std::vector<Byte>(32 * 8193));
    rejects([&] { load_image(file); }, "Long PNG edge accepted");
    png(file, 4097, 4096, PNG_FORMAT_GRAY, std::vector<Byte>(4097 * 4096));
    rejects([&] { load_image(file); }, "Excessive PNG pixel count accepted");
    std::ofstream(file, std::ios::binary) << "not a PNG or JPEG";
    rejects([&] { load_image(file); }, "Unsupported format accepted");
}

float sample(const std::vector<float>& pixels, int x, int y, int c = 0) {
    return pixels.at(3 * (y * 1024 + x) + c);
}

void alpha_crop(const fs::path& file) {
    // The 80x40 foreground touches the left edge. Its 88x88 crop starts at (-4, 0).
    constexpr int w = 144, h = 88;
    std::vector<Byte> pixels(4 * w * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            Byte* p = pixels.data() + 4 * (y * w + x);
            p[0] = 255;
            p[1] = 64;
            p[3] = 12;
            if (x < 80 && y >= 24 && y < 64) p[3] = 255;
            if (x >= 28 && x < 52 && y >= 35 && y < 53) p[3] = 128;
        }
    }
    png(file, w, h, PNG_FORMAT_RGBA, pixels);
    const auto image = load_image(file);
    require(image.alpha.size() == w * h && image.alpha[44 * w + 40] == 128 / 255.f, "Missing PNG alpha");
    const auto crop = crop_subject(image, {});
    require(crop.size() == 3 * 1024 * 1024 && sample(crop, 512, 512) == 128 / 255.f &&
                sample(crop, 512, 512, 1) == 32 / 255.f,
            "Straight alpha must be composited once");
    require(sample(crop, 8, 512) == 0 && sample(crop, 200, 512) == 1 && sample(crop, 512, 200) == 0 &&
                sample(crop, 512, 350) == 1,
            "Off-center crop, low alpha threshold or black padding");

    const auto loose = crop_subject(image, {}, .5);
    const auto tight = crop_subject(image, {}, 1);
    require(sample(loose, 200, 512) == 0 && sample(loose, 300, 512) == 1 && sample(tight, 8, 512) == 1 &&
                sample(tight, 512, 200) == 0,
            "Subject fill must change framing without stretching the image");

    Image hollow{64, 64, std::vector<float>(64 * 64 * 3, 1), std::vector<float>(64 * 64, 1)};
    for (int y = 16; y < 48; ++y)
        std::fill_n(hollow.alpha.begin() + y * 64 + 16, 32, 0.f);
    const auto ring = crop_subject(hollow, {});
    require(sample(ring, 512, 512) == 0 && sample(ring, 120, 512) == 1, "Inverted real PNG alpha");
}

void preprocessing() {
    // At scale 2 the antialiased Catmull-Rom impulse weights are 111/256
    // and 29/256 before the 8-bit rounding step. There is no center crop.
    Image image{2048, 32, std::vector<float>(2048 * 32 * 3), {}};
    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 2048; ++x) {
            float* p = image.rgb.data() + (2048 * y + x) * 3;
            p[0] = x == 1024;
            p[1] = .31f;
            p[2] = y >= 16;
        }
    }
    const auto input = mask_input(image);
    auto near = [](float a, float b) { return std::abs(a - b) < 1e-5f; };
    require(near(sample(input, 512, 512), (111 / 255.f - .485f) / .229f) &&
                near(sample(input, 511, 512), (29 / 255.f - .485f) / .229f) &&
                near(sample(input, 510, 512), -.485f / .229f),
            "Antialiased, clamped bicubic input");
    require(near(sample(input, 512, 512, 1), (79 / 255.f - .456f) / .224f) &&
                near(sample(input, 512, 0, 2), -.406f / .225f) &&
                near(sample(input, 512, 1023, 2), .594f / .225f),
            "BiRefNet must receive normalized HWC without cropping");

    const std::array<float, 12> step{0, .5f, 0, 0, .5f, 0, 1, .5f, 0, 1, .5f, 0};
    const auto up = lanczos(step, 4, 1, 8);
    require(up[3 * 3] == 54 / 255.f && up[3 * 4] == 201 / 255.f && up[1] == 127 / 255.f,
            "Lanczos lobes or truncation before resize");
    rejects([&] { lanczos(step, 4, 2, 8); }, "Invalid RGB length accepted");
}

void logits_crop() {
    const Image image{32, 32, std::vector<float>(32 * 32 * 3, 1), {}};
    rejects([&] { crop_subject(image, {}); }, "Missing mask accepted");
    rejects([&] { crop_subject(image, image.rgb); }, "Wrong logit shape accepted");
    std::vector<float> logits(1024 * 1024, 8);
    for (int y = 0; y < 1024; ++y)
        for (int x = 13; x <= 18; ++x)
            std::fill_n(logits.begin() + y * 1024 + x * 32 + 15, 2, 0.f);
    // Half-pixel cubic sampling sees [8,0,0,8], giving -1.5 before sigmoid.
    const auto crop = crop_subject(image, logits);
    require(sample(crop, 512, 512) == 46 / 255.f && sample(crop, 190, 512) == 254 / 255.f,
            "Logits must be interpolated before sigmoid with align_corners=false");
    std::fill(logits.begin(), logits.end(), -8.f);
    require(sample(crop_subject(image, logits), 512, 512) == 1, "Missing inverted-mask fallback");
}
} // namespace

int main() try {
    const TempDir temp;
    const auto file = temp.path / "image.bin";
    formats_and_bounds(file);
    alpha_crop(file);
    preprocessing();
    logits_crop();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
