#include "geometry/material.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

#include <nlohmann/json.hpp>
#include <png.h>

namespace {
namespace fs = std::filesystem;
using nlohmann::json;
using pi3d::Face;
using pi3d::Mesh;
using pi3d::Point;
using pi3d::write_glb;

struct TempDir {
    fs::path path;
    TempDir() {
        std::random_device rng;
        do {
            path = fs::temp_directory_path() / ("pi3d-glb-" + std::to_string(rng()));
        } while (!fs::create_directory(path));
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void rejects(const fs::path& path, Mesh mesh) {
    try {
        write_glb(path, std::move(mesh));
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("Unexpectedly accepted GLB output");
}

Point subtract(const Point& a, const Point& b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

float dot(const Point& a, const Point& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Point face_normal(const Mesh& mesh, const Face& face) {
    const auto& a = mesh.vertices.at(face[0]);
    const auto u = subtract(mesh.vertices.at(face[1]), a);
    const auto v = subtract(mesh.vertices.at(face[2]), a);
    return {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
}

struct Model {
    Mesh mesh;
    std::vector<Point> normals;
};

Model load(const fs::path& path, const pi3d::Maps* maps = nullptr) {
    std::ifstream in(path, std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    auto read = [&](void* data, std::size_t size) { in.read(static_cast<char*>(data), size); };
    std::uint32_t header[5], bin[2];
    read(header, sizeof(header));
    check(header[0] == 0x46546c67 && header[1] == 2 && header[2] == fs::file_size(path) &&
              header[3] % 4 == 0 && header[4] == 0x4e4f534a,
          "Invalid GLB header");
    std::string text(header[3], '\0');
    read(text.data(), text.size());
    read(bin, sizeof(bin));
    const auto start = 28 + text.size();
    check(bin[0] % 4 == 0 && bin[0] + start == header[2] && bin[1] == 0x004e4942, "Invalid BIN chunk");
    const auto doc = json::parse(text);
    const auto& buffer = doc.at("buffers").at(0);
    check(doc.at("asset").at("version") == "2.0" && !buffer.contains("uri") &&
              buffer.at("byteLength") == bin[0],
          "Expected an embedded GLB 2.0 buffer");
    const auto node = doc.at("scenes").at(0).at("nodes").at(0).get<std::size_t>();
    const auto& root = doc.at("nodes").at(node);
    check(!root.contains("matrix") && !root.contains("rotation"), "Unexpected axis transform");
    const auto& primitive = doc.at("meshes").at(root.at("mesh").get<std::size_t>()).at("primitives").at(0);
    const auto& attrs = primitive.at("attributes");
    auto accessor = [&](const json& ref) -> const json& {
        return doc.at("accessors").at(ref.get<std::size_t>());
    };
    auto unpack = [&](const json& a, auto& dst, bool indices) {
        const auto& view = doc.at("bufferViews").at(a.at("bufferView").get<std::size_t>());
        const auto count = a.at("count").get<std::size_t>();
        check(a.at("componentType") == (indices ? 5125 : 5126) &&
                  a.at("type") == (indices ? "SCALAR" : "VEC3") && count && (!indices || count % 3 == 0),
              "Wrong accessor type or count");
        dst.resize(indices ? count / 3 : count);
        const auto bytes = dst.size() * sizeof(dst.front());
        const auto offset = view.value("byteOffset", 0u) + a.value("byteOffset", 0u);
        check(offset % 4 == 0 && offset + bytes <= bin[0] &&
                  bytes <= view.at("byteLength").get<std::size_t>(),
              "Invalid accessor range");
        in.seekg(start + offset);
        read(dst.data(), bytes);
    };
    Model out;
    if (maps) {
        const auto& mat = doc.at("materials").at(primitive.at("material").get<unsigned>());
        const auto& pbr = mat.at("pbrMetallicRoughness");
        check(pbr.value("metallicFactor", 1.f) == 1.f && pbr.value("roughnessFactor", 1.f) == 1.f,
              "PBR factor disables packed maps");
        const auto& uv = accessor(attrs.at("TEXCOORD_0"));
        const auto& tangent = accessor(attrs.at("TANGENT"));
        check(uv.at("type") == "VEC2" && tangent.at("type") == "VEC4" &&
                  uv.at("count") == accessor(attrs.at("POSITION")).at("count") &&
                  tangent.at("count") == uv.at("count"),
              "Incomplete tangent or UV stream");
        auto texture = [&](const json& slot, const auto& expected) {
            const auto& tex = doc.at("textures").at(slot.at("index").get<unsigned>());
            const auto& img = doc.at("images").at(tex.at("source").get<unsigned>());
            const auto& view = doc.at("bufferViews").at(img.at("bufferView").get<unsigned>());
            const auto offset = view.at("byteOffset").get<unsigned>();
            std::vector<unsigned char> data(view.at("byteLength").get<unsigned>());
            check(img.at("mimeType") == "image/png" && !img.contains("uri") && offset % 4 == 0 &&
                      offset + data.size() <= bin[0],
                  "Invalid embedded texture");
            in.seekg(start + offset);
            read(data.data(), data.size());
            png_image png{};
            png.version = PNG_IMAGE_VERSION;
            check(png_image_begin_read_from_memory(&png, data.data(), data.size()), "Bad PNG header");
            png.format = PNG_FORMAT_RGB;
            std::vector<unsigned char> rgb(PNG_IMAGE_SIZE(png));
            check(png_image_finish_read(&png, nullptr, rgb.data(), 0, nullptr) && rgb == expected,
                  "Texture assigned to the wrong slot or corrupted");
        };
        texture(pbr.at("baseColorTexture"), maps->base);
        texture(pbr.at("metallicRoughnessTexture"), maps->orm);
        texture(mat.at("occlusionTexture"), maps->orm);
        texture(mat.at("normalTexture"), maps->normal);
    }
    const auto& positions = accessor(attrs.at("POSITION"));
    unpack(positions, out.mesh.vertices, false);
    unpack(accessor(attrs.at("NORMAL")), out.normals, false);
    unpack(accessor(primitive.at("indices")), out.mesh.faces, true);
    check(out.normals.size() == out.mesh.vertices.size(), "Missing vertex normals");
    for (const auto& n : out.normals)
        check(std::abs(dot(n, n) - 1) < 1e-5f, "Non-unit normal");
    for (int k = 0; k < 3; ++k) {
        const auto [low, high] =
            std::ranges::minmax_element(out.mesh.vertices, {}, [k](const Point& p) { return p[k]; });
        check(positions.at("min").at(k) == (*low)[k] && positions.at("max").at(k) == (*high)[k],
              "Wrong bounds");
    }
    return out;
}

const Mesh sheet{{{-.25f, -.25f, -.125f}, {-.25f, -.25f, .125f}, {.25f, -.25f, .125f}, {.25f, -.25f, -.125f}},
                 {{0, 1, 2}, {0, 3, 2}}};

void closed(const fs::path& path) {
    // Two tetrahedra with opposite seed winding, an unused extremum, and two degenerate faces.
    const Mesh input{{{.5f, .5f, .5f},
                      {-.25f, -.25f, 0},
                      {-.125f, -.25f, 0},
                      {-.25f, .25f, 0},
                      {-.25f, -.25f, .25f},
                      {.125f, -.25f, 0},
                      {.25f, -.25f, 0},
                      {.125f, .25f, 0},
                      {.125f, -.25f, .25f},
                      {-.1875f, -.25f, 0}},
                     {{1, 2, 3},
                      {1, 2, 4},
                      {1, 3, 4},
                      {2, 4, 3},
                      {5, 7, 6},
                      {5, 8, 6},
                      {5, 8, 7},
                      {6, 7, 8},
                      {1, 9, 2},
                      {1, 1, 2}}};
    write_glb(path, input);
    rejects(path, sheet);
    const auto [mesh, normals] = load(path);
    check(mesh.faces.size() == 8 && std::is_permutation(mesh.vertices.begin(), mesh.vertices.end(),
                                                        input.vertices.begin() + 1, input.vertices.end() - 1),
          "Wrong vertex or face compaction");
    for (const auto& f : mesh.faces) {
        const auto& a = mesh.vertices.at(f[0]);
        const Point center{a[0] < 0 ? -.21875f : .15625f, -.125f, .0625f};
        check(dot(face_normal(mesh, f), subtract(a, center)) > 0, "Inward tetrahedron face");
    }
    const auto corner = std::ranges::find(mesh.vertices, input.vertices[1]) - mesh.vertices.begin();
    check(dot(normals.at(corner), {-4, -1, -2}) > .99999f * std::sqrt(21.f), "Wrong area-weighted normal");
}

void open_sheet(const fs::path& path) {
    write_glb(path, sheet);
    const auto [mesh, normals] = load(path);
    check(mesh.faces.size() == 2 && std::ranges::is_permutation(mesh.vertices, sheet.vertices),
          "Changed sheet");
    for (const auto& f : mesh.faces)
        check(face_normal(mesh, f)[1] > 0, "Inconsistent open winding");
    for (const auto& n : normals)
        check(n[1] > .99999f, "Expected Y-up normals below the origin");
}

void non_manifold(const fs::path& path) {
    write_glb(path, {{{0, 0, 0}, {.25f, 0, 0}, {0, .25f, 0}, {0, 0, .25f}, {0, -.25f, -.25f}},
                     {{0, 1, 2}, {0, 1, 3}, {0, 1, 4}}});
    const auto [mesh, normals] = load(path);
    check(mesh.faces.size() == 3 && normals.size() == 5, "Missing non-manifold geometry");
    for (std::size_t i = 0; i < normals.size(); ++i) {
        const auto& p = mesh.vertices[i];
        if (p[1] || p[2]) check(dot(normals[i], {0, -p[2], p[1]}) > 0, "Propagated across a three-face edge");
    }
}

void solid(const fs::path& path) {
    // A closed beam with a floating triangle inside. The interior sheet must not
    // survive the solid pass or receive a separate set of shading normals.
    const Mesh beam{{{0, 0, 0},
                     {1, 0, 0},
                     {1, .1f, 0},
                     {0, .1f, 0},
                     {0, 0, .1f},
                     {1, 0, .1f},
                     {1, .1f, .1f},
                     {0, .1f, .1f},
                     {.5f, .03f, .03f},
                     {.5f, .07f, .03f},
                     {.5f, .03f, .07f}},
                    {{0, 1, 2},
                     {0, 2, 3},
                     {4, 5, 6},
                     {4, 6, 7},
                     {0, 4, 5},
                     {0, 5, 1},
                     {1, 5, 6},
                     {1, 6, 2},
                     {2, 6, 7},
                     {2, 7, 3},
                     {3, 7, 4},
                     {3, 4, 0},
                     {8, 9, 10}}};
    write_glb(path, pi3d::solid_surface(beam), 500);
    const auto [mesh, normals] = load(path);
    for (const auto& [x, y, z] : mesh.vertices)
        check(x < .01f || x > .99f || y < .01f || y > .09f || z < .01f || z > .09f,
              "Interior sheet survived");
    check(mesh.faces.size() + 4 == 2 * mesh.vertices.size(), "Beam surface was not welded");
}

void separated_sheets() {
    Mesh grid;
    for (unsigned i = 0; i <= 40; ++i) {
        const float z = float(i);
        grid.vertices.insert(grid.vertices.end(), {{0, 0, z}, {1, 0, z}, {0, 1, z}});
        grid.faces.push_back({3 * i, 3 * i + 1, 3 * i + 2});
    }
    const auto ordered = pi3d::solid_surface(grid);
    for (unsigned i = 0; i < grid.faces.size(); ++i)
        check(std::any_of(ordered.vertices.begin(), ordered.vertices.end(),
                          [i](Point p) { return std::abs(p[2] - float(i)) < .2f; }),
              "A separated sheet disappeared from the surface");
    std::reverse(grid.faces.begin(), grid.faces.end());
    const auto reversed = pi3d::solid_surface(grid);
    check(ordered.vertices == reversed.vertices && ordered.faces == reversed.faces,
          "Reordering separated sheets changed the solid surface");
}

void simplify(const fs::path& path) {
    Mesh plane;
    for (unsigned y = 0; y <= 16; ++y)
        for (unsigned x = 0; x <= 16; ++x) {
            plane.vertices.push_back({x / 16.f, y / 16.f, 0});
            if (x == 16 || y == 16) continue;
            const auto i = y * 17 + x;
            plane.faces.push_back({i, i + 1, i + 18});
            plane.faces.push_back({i, i + 18, i + 17});
        }
    write_glb(path, std::move(plane), 96);
    const auto [mesh, normals] = load(path);
    check(!mesh.faces.empty() && mesh.faces.size() <= 96, "Triangle target ignored on a flat surface");
    double area = 0;
    for (const auto& face : mesh.faces)
        area += face_normal(mesh, face)[2] * .5;
    check(std::abs(area - 1) < 1e-5, "Simplification broke the outline or winding");
}

void textured(const fs::path& path) {
    pi3d::Atlas atlas{sheet,
                      std::vector<Point>(4, {0, 1, 0}),
                      {{0, 0}, {0, 1}, {1, 1}, {1, 0}},
                      std::vector<pi3d::Tangent>(4, {1, 0, 0, -1})};
    const pi3d::Maps maps{2,
                          {200, 40, 80, 20, 70, 60, 40, 15, 130, 170, 100, 200},
                          {210, 46, 3, 230, 200, 218, 255, 41, 0, 80, 220, 250},
                          {128, 128, 255, 135, 120, 254, 123, 140, 254, 128, 128, 255}};
    pi3d::write_textured_glb(path, atlas, maps);
    const auto [mesh, normals] = load(path, &maps);
    check(sheet.vertices == mesh.vertices && sheet.faces == mesh.faces && normals == atlas.normals,
          "Texture export changed geometry");
}

void invalid(const fs::path& path) {
    rejects(path, {});
    rejects(path, {{{0, 0, 0}, {0, .125f, 0}, {0, .25f, 0}}, {{0, 1, 2}}});
    auto bad = sheet;
    bad.faces.push_back({0, 2, 4});
    rejects(path, std::move(bad));
    bad = sheet;
    bad.vertices[1][2] = std::numeric_limits<float>::quiet_NaN();
    rejects(path, std::move(bad));
    check(!fs::exists(path), "Invalid mesh left a partial file");
}
} // namespace

int main() try {
    const TempDir temp;
    closed(temp.path / "closed.glb");
    open_sheet(temp.path / "sheet.glb");
    non_manifold(temp.path / "fan.glb");
    simplify(temp.path / "simplified.glb");
    solid(temp.path / "solid.glb");
    separated_sheets();
    textured(temp.path / "textured.glb");
    invalid(temp.path / "bad.glb");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
