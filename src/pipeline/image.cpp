#include "image.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <system_error>
#include <sys/mman.h>
#include <sys/stat.h>
#include <type_traits>

#include <png.h>
#include <turbojpeg.h>

namespace pi3d {
namespace {
using Byte = unsigned char;
constexpr int side = 1024;

void dimensions(int width, int height, int minimum = 32) {
    if (width < minimum || height < minimum || width > 8192 || height > 8192 || width * height > 4096 * 4096)
        throw std::invalid_argument("Image dimensions out of range: " + std::to_string(width) + "x" +
                                    std::to_string(height));
}

void validate(const Image& image) {
    dimensions(image.width, image.height);
    const std::size_t pixels = image.width * image.height;
    if (image.rgb.size() != 3 * pixels || (!image.alpha.empty() && image.alpha.size() != pixels))
        throw std::invalid_argument("Image data does not match dimensions");
}

Image unpack(const Byte* data, int width, int height, int stride) {
    const int n = width * height;
    Image image{width, height, std::vector<float>(3 * n), {}};
    bool transparent = false;
    for (int i = 0; i < n; ++i) {
        for (int c = 0; c < 3; ++c)
            image.rgb[3 * i + c] = data[stride * i + c] / 255.f;
        if (stride == 4 && data[4 * i + 3] != 255) transparent = true;
    }
    if (transparent) {
        image.alpha.resize(n);
        for (int i = 0; i < n; ++i)
            image.alpha[i] = data[4 * i + 3] / 255.f;
    }
    return image;
}

Image decode_png(const Byte* data, std::size_t length) {
    png_image png{};
    png.version = PNG_IMAGE_VERSION;
    const std::unique_ptr<png_image, decltype(&png_image_free)> cleanup(&png, png_image_free);
    if (!png_image_begin_read_from_memory(&png, data, length)) throw std::invalid_argument(png.message);
    dimensions(png.width, png.height);
    const bool alpha = png.format & PNG_FORMAT_FLAG_ALPHA;
    png.format = alpha ? PNG_FORMAT_RGBA : PNG_FORMAT_RGB;
    auto pixels = std::make_unique_for_overwrite<Byte[]>(PNG_IMAGE_SIZE(png));
    if (!png_image_finish_read(&png, nullptr, pixels.get(), 0, nullptr))
        throw std::invalid_argument(png.message);
    return unpack(pixels.get(), png.width, png.height, alpha ? 4 : 3);
}

Image decode_jpeg(const Byte* data, std::size_t length) {
    const std::unique_ptr<void, decltype(&tj3Destroy)> decoder(tj3Init(TJINIT_DECOMPRESS), tj3Destroy);
    const auto handle = decoder.get();
    if (!handle || tj3Set(handle, TJPARAM_STOPONWARNING, 1) || tj3DecompressHeader(handle, data, length))
        throw std::invalid_argument(tj3GetErrorStr(handle));
    const int width = tj3Get(handle, TJPARAM_JPEGWIDTH), height = tj3Get(handle, TJPARAM_JPEGHEIGHT);
    dimensions(width, height);
    auto pixels = std::make_unique_for_overwrite<Byte[]>(3 * width * height);
    if (tj3Decompress8(handle, data, length, pixels.get(), 0, TJPF_RGB))
        throw std::invalid_argument(tj3GetErrorStr(handle));
    return unpack(pixels.get(), width, height, 3);
}

Byte quantize(float value) {
    return static_cast<Byte>(std::clamp(value * 255.f, 0.f, 255.f));
}

// CLIP uses antialiased cubic convolution. The inverse mask transform instead
// uses a four-tap cubic with edge replication and no low-pass filtering.
enum class Kernel { clip, logits, pillow };
constexpr int unit = 1 << 22; // Pillow's signed fixed-point coefficients for byte images

float cubic(float x, float a) {
    x = std::abs(x);
    if (x <= 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
    if (x < 2) return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;
    return 0;
}

double sinc(double x) {
    const double t = std::numbers::pi * x;
    return x == 0 ? 1 : std::sin(t) / t;
}

template <Kernel K> struct Axis {
    static constexpr bool bytes = K == Kernel::pillow;
    using Weight = std::conditional_t<bytes, int, float>;
    struct Tap {
        int index;
        Weight weight;
    };
    std::vector<Tap> taps;
    std::vector<int> offsets;
    int span;

    Axis(int input, int output) : offsets(output + 1) {
        using Real = std::conditional_t<bytes, double, float>;
        const Real scale = Real(input) / output;
        const Real stretch = K == Kernel::logits ? 1 : std::max(scale, Real(1));
        const Real radius = (bytes ? 3 : 2) * stretch;
        span = std::min(input, int(std::ceil(2 * radius)) + 1);
        taps.reserve(output * span);
        std::vector<Real> values(std::max(span, 4));
        for (int i = 0; i < output; ++i) {
            const Real center = (i + Real(.5)) * scale;
            int first = std::max(0, int(center - radius + Real(.5)));
            int end = std::min(input, int(center + radius + Real(.5)));
            if constexpr (K == Kernel::logits) {
                first = int(std::floor(center - .5f)) - 1;
                end = first + 4;
            }
            Real total = 0;
            for (int j = first; j < end; ++j) {
                const Real d = (j - center + Real(.5)) / stretch;
                Real weight;
                if constexpr (bytes)
                    weight = std::abs(d) < 3 ? sinc(d) * sinc(d / 3) : 0;
                else
                    weight = cubic(d, K == Kernel::clip ? -.5f : -.75f);
                values[j - first] = weight;
                total += weight;
            }
            for (int j = first; j < end; ++j) {
                Real weight = values[j - first];
                if constexpr (K != Kernel::logits) weight /= total;
                if constexpr (bytes)
                    taps.push_back({j, int(std::lround(weight * unit))});
                else
                    taps.push_back({std::clamp(j, 0, input - 1), weight});
            }
            offsets[i + 1] = int(taps.size());
        }
    }

    std::span<const Tap> operator[](int i) const {
        return {taps.data() + offsets[i], std::size_t(offsets[i + 1] - offsets[i])};
    }
};

// Horizontal rows enter the vertical filter in increasing order. Only its
// footprint is live; neither a full intermediate nor a padded canvas is needed.
template <Kernel K, int channels, class Row>
std::vector<float> resize(int width, int height, int out_w, int out_h, Row source) {
    constexpr bool bytes = K == Kernel::pillow;
    using Sum = typename Axis<K>::Weight;
    using Sample = std::conditional_t<bytes, Byte, float>;
    auto finish = [](Sum sum) -> Sample {
        if constexpr (bytes)
            return Byte(std::clamp((sum + unit / 2) >> 22, 0, 255));
        else
            return sum;
    };
    const int pitch = out_w * channels;
    std::vector<float> output(out_h * pitch);
    if (width == out_w && height == out_h) {
        for (int y = 0; y < height; ++y) {
            const auto* row = source(y);
            for (int i = 0; i < pitch; ++i)
                output[y * pitch + i] = row[i] / (bytes ? 255.f : 1.f);
        }
        return output;
    }
    const Axis<K> xs(width, out_w), ys(height, out_h);
    auto cache = std::make_unique_for_overwrite<Sample[]>(ys.span * pitch);
    std::vector<Sum> sums(pitch);
    int last = -1;
    for (int y = 0; y < out_h; ++y) {
        std::fill(sums.begin(), sums.end(), 0);
        for (const auto [sy, wy] : ys[y]) {
            auto* row = cache.get() + (sy % ys.span) * pitch;
            if (sy > last) {
                const auto* input = source(sy);
                for (int x = 0; x < out_w; ++x) {
                    std::array<Sum, channels> pixel{};
                    for (const auto [sx, wx] : xs[x])
                        for (int c = 0; c < channels; ++c)
                            pixel[c] += wx * input[sx * channels + c];
                    for (int c = 0; c < channels; ++c)
                        row[x * channels + c] = finish(pixel[c]);
                }
                last = sy;
            }
            for (int i = 0; i < pitch; ++i)
                sums[i] += wy * row[i];
        }
        for (int i = 0; i < pitch; ++i)
            output[y * pitch + i] = finish(sums[i]) / (bytes ? 255.f : 1.f);
    }
    return output;
}

template <int channels, class Pixel>
std::vector<float> pillow(int width, int height, int out_w, int out_h, Pixel pixel) {
    auto line = std::make_unique_for_overwrite<Byte[]>(width * channels);
    return resize<Kernel::pillow, channels>(width, height, out_w, out_h, [&](int y) {
        for (int x = 0; x < width; ++x)
            for (int c = 0; c < channels; ++c)
                line[x * channels + c] = quantize(pixel(x, y, c));
        return line.get();
    });
}

std::vector<float> resize_rgb(std::span<const float> rgb, int w, int h, int out_w, int out_h) {
    return pillow<3>(w, h, out_w, out_h, [&](int x, int y, int c) { return rgb[(y * w + x) * 3 + c]; });
}

bool inverted(std::span<const float> mask, int w, int h) {
    double border = 0;
    for (int x = 0; x < w; ++x)
        border += mask[x] + mask[(h - 1) * w + x];
    for (int y = 0; y < h; ++y)
        border += mask[y * w] + mask[y * w + w - 1];
    if (border <= w + h) return false;
    const int dx = w / 4, dy = h / 4;
    double center = 0;
    for (int y = dy; y < h - dy; ++y)
        for (int x = dx; x < w - dx; ++x)
            center += mask[y * w + x];
    return center < .5 * (w - 2 * dx) * (h - 2 * dy);
}

struct Bounds {
    int left = side, top = side, right = -1, bottom = -1;
    void include(int x, int y) {
        left = std::min(left, x);
        top = std::min(top, y);
        right = std::max(right, x);
        bottom = std::max(bottom, y);
    }
    bool empty() const { return right < 0; }
};
} // namespace

Image load_image(const std::filesystem::path& path) {
    // Both decoders can inspect headers directly in the file mapping, before
    // committing storage for pixels or copying an unbounded compressed file.
    auto close = [](std::FILE* f) { std::fclose(f); };
    const std::unique_ptr<std::FILE, decltype(close)> file(std::fopen(path.c_str(), "rb"), close);
    struct stat info{};
    if (!file || fstat(fileno(file.get()), &info))
        throw std::system_error(errno, std::generic_category(), "Cannot read image: " + path.string());
    if (!S_ISREG(info.st_mode) || info.st_size < 8)
        throw std::invalid_argument("Cannot read image: " + path.string());
    const auto length = std::size_t(info.st_size);
    auto* data = static_cast<Byte*>(mmap(nullptr, length, PROT_READ, MAP_PRIVATE, fileno(file.get()), 0));
    if (data == MAP_FAILED)
        throw std::system_error(errno, std::generic_category(), "Cannot map image: " + path.string());
    auto unmap = [length](Byte* p) { munmap(p, length); };
    const std::unique_ptr<Byte, decltype(unmap)> mapping(data, unmap);
    if (png_sig_cmp(data, 0, 8) == 0) return decode_png(data, length);
    if (data[0] == 0xff && data[1] == 0xd8) return decode_jpeg(data, length);
    throw std::invalid_argument("Expected a PNG or JPEG image: " + path.string());
}

std::vector<float> mask_input(const Image& image) {
    validate(image);
    auto pixels = resize<Kernel::clip, 3>(image.width, image.height, side, side,
                                          [&](int y) { return image.rgb.data() + y * image.width * 3; });
    constexpr float mean[] = {.485f, .456f, .406f}, deviation[] = {.229f, .224f, .225f};
    for (int i = 0; i < side * side; ++i) {
        for (int c = 0; c < 3; ++c) {
            float& value = pixels[3 * i + c];
            value = (std::nearbyint(std::clamp(255.f * value, 0.f, 255.f)) / 255.f - mean[c]) / deviation[c];
        }
    }
    return pixels;
}

std::vector<float> crop_subject(const Image& image, std::span<const float> logits, double fill) {
    if (!(fill >= .5 && fill <= 1)) throw std::invalid_argument("subject fill must be between 0.5 and 1");
    validate(image);
    int w = image.width, h = image.height;
    std::vector<float> prediction;
    std::span<const float> alpha = image.alpha;
    const bool predicted = !logits.empty();
    if (predicted) {
        if (logits.size() != side * side) throw std::invalid_argument("Expected 1024x1024 foreground logits");
        prediction =
            resize<Kernel::logits, 1>(side, side, w, h, [&](int y) { return logits.data() + y * side; });
        for (float& value : prediction) {
            if (!std::isfinite(value)) throw std::runtime_error("Non-finite foreground logits");
            value = 1.f / (1.f + std::exp(-value));
        }
        alpha = prediction;
    } else if (alpha.empty())
        throw std::invalid_argument("Expected image alpha or foreground logits");

    // User-provided PNG alpha has known polarity, even for a hollow subject.
    const bool flip = predicted && inverted(alpha, w, h);
    auto threshold = [&](int i) {
        const float a = flip ? 1.f - alpha[i] : alpha[i];
        return a < .05f ? 0.f : a;
    };
    std::vector<float> small_rgb, small_mask;
    std::span<const float> rgb = image.rgb;
    if (std::max(w, h) > side) {
        const double scale = double(side) / std::max(w, h);
        const int nw = int(w * scale), nh = int(h * scale);
        small_rgb = resize_rgb(rgb, w, h, nw, nh);
        small_mask = pillow<1>(w, h, nw, nh, [&](int x, int y, int) { return threshold(y * w + x); });
        rgb = small_rgb;
        w = nw;
        h = nh;
    }
    auto mask = [&](int i) { return small_mask.empty() ? threshold(i) : small_mask[i]; };
    Bounds fg, bg;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const Byte a = quantize(mask(y * w + x));
            if (a > 204)
                fg.include(x, y);
            else if (predicted && a < 51)
                bg.include(x, y);
        }
    }
    const bool reverse = fg.empty() && !bg.empty();
    if (reverse) fg = bg;
    int left = 0, top = 0, crop_w = w, crop_h = h;
    if (!fg.empty()) {
        const int extent = 1 + std::max(fg.right - fg.left, fg.bottom - fg.top);
        const int half = (int(extent * (1 / fill)) + 1) / 2;
        left = int((fg.left + fg.right) * .5 - half);
        top = int((fg.top + fg.bottom) * .5 - half);
        crop_w = crop_h = 2 * half;
    }
    return pillow<3>(crop_w, crop_h, side, side, [&](int x, int y, int c) {
        x += left;
        y += top;
        if (x < 0 || y < 0 || x >= w || y >= h) return 0.f;
        const int i = y * w + x;
        const float a = mask(i);
        return rgb[3 * i + c] * (reverse ? 1.f - a : a);
    });
}

std::vector<float> lanczos(std::span<const float> rgb, int width, int height, int output_side) {
    dimensions(width, height, 1);
    dimensions(output_side, output_side, 1);
    if (rgb.size() != std::size_t(width * height * 3)) throw std::invalid_argument("Invalid RGB data size");
    return resize_rgb(rgb, width, height, output_side, output_side);
}
} // namespace pi3d
