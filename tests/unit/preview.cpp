#include "geometry/material.hpp"

#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>

#include <png.h>

namespace {
namespace fs = std::filesystem;
using namespace pi3d;

struct TempDir {
    fs::path path;
    TempDir() {
        std::random_device rng;
        do {
            path = fs::temp_directory_path() / ("pi3d-preview-" + std::to_string(rng()));
        } while (!fs::create_directory(path));
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

void preview(const fs::path& path, bool pixal) {
    // The blue sheet straddles the front panel in draw order. Translate both off the origin.
    Atlas atlas;
    atlas.mesh = {{{2.5f, .6f, .4f},
                   {3.5f, .6f, .4f},
                   {3.5f, 1.4f, .4f},
                   {2.5f, 1.4f, .4f},
                   {2, .4f, 0},
                   {4, .4f, 0},
                   {4, 1.6f, 0},
                   {2, 1.6f, 0}},
                  {{4, 5, 6}, {0, 1, 2}, {0, 2, 3}, {4, 6, 7}}};
    if (!pixal)
        for (auto& p : atlas.mesh.vertices)
            p = {p[2], p[1], -p[0]};
    atlas.normals.assign(8, pixal ? Point{0, 0, 1} : Point{1, 0, 0});
    atlas.tangents.assign(8, pixal ? Tangent{1, 0, 0, -1} : Tangent{0, 0, -1, -1});
    atlas.uv = {{0, .25f}, {1, .25f}, {1, 0}, {0, 0}, {0, 1}, {1, 1}, {1, .75f}, {0, .75f}};
    const Maps maps{2,
                    {150, 8, 8, 8, 150, 8, 8, 8, 220, 8, 8, 220},
                    {255, 190, 0, 255, 190, 0, 255, 190, 0, 255, 190, 0},
                    {128, 128, 255, 128, 128, 255, 128, 128, 255, 128, 128, 255}};
    write_preview(path, atlas, maps, pixal);
    if (pixal) {
        try {
            write_preview(path, atlas, maps, false);
            throw std::runtime_error("overwrote an existing preview");
        } catch (const std::system_error& e) {
            check(e.code() == std::errc::file_exists, "unexpected preview write failure");
        }
    }

    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    check(png_image_begin_read_from_file(&image, path.c_str()), "not a PNG");
    const bool format = image.width == 768 && image.height == 768 && image.format == PNG_FORMAT_RGB;
    std::vector<png_byte> rgb(PNG_IMAGE_SIZE(image));
    check(png_image_finish_read(&image, nullptr, rgb.data(), 0, nullptr), "invalid PNG data");
    check(format, "expected a 768x768 RGB8 preview");
    auto pixel = [&](int x, int y) {
        const int i = 3 * (y * 768 + x);
        return std::array{rgb[i], rgb[i + 1], rgb[i + 2]};
    };
    const auto bg = pixel(0, 0);
    check(bg[0] == bg[1] && bg[1] == bg[2] && bg[0] > 80 && bg[0] < 170, "expected neutral grey");
    check(pixel(24, 384) == bg && pixel(743, 384) == bg && pixel(384, 145) == bg && pixel(384, 622) == bg,
          "preview clipped or off-center");
    for (auto p : {pixel(72, 384), pixel(695, 384), pixel(384, 220), pixel(384, 565)})
        check(p[2] > 160 && p[0] < 70 && p[1] < 70, "wrong framing or UV origin on back sheet");
    const auto left = pixel(300, 384), right = pixel(515, 384);
    check(left[0] > 110 && left[0] < 185 && left[1] < 70 && left[2] < 70, "missing near red texel");
    check(right[1] > 110 && right[1] < 185 && right[0] < 70 && right[2] < 70, "missing near green texel");
}
} // namespace

int main() try {
    const TempDir temp;
    preview(temp.path / "pixal.png", true);
    preview(temp.path / "trellis.png", false);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
