#include "decoder.hpp"

#include "ops.hpp"
#include "vae_ops.hpp"

#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace pi3d {
namespace {
constexpr int threads = 256;
int blocks(int n) {
    return (n + threads - 1) / threads;
}

template <class T> VaeOps::Buffer<T> upload(VaeOps& ops, std::span<const T> data) {
    auto buffer = ops.allocate<T>(data.size());
    check(cudaMemcpy(buffer.get(), data.data(), data.size_bytes(), cudaMemcpyHostToDevice));
    return buffer;
}

struct LatentSpace {
    const char* prefix;
    int outputs;
    float mean[32], scale[32]; // sampler channel order
};

constexpr LatentSpace shape_slat{
    "shape_dec",
    7,
    {.781296f,  .018091f,   -.495192f, -.558457f,  1.060530f, .093252f,   1.518149f,  -.933218f,
     -.732996f, 2.604095f,  -.118341f, -2.143904f, .495076f,  -2.179512f, -2.130751f, -.996944f,
     .261421f,  -2.217463f, 1.260067f, -.150213f,  3.790713f, 1.481266f,  -1.046058f, -1.523667f,
     -.059621f, 2.220780f,  1.621212f, .877230f,   .567247f,  -3.175944f, -3.186688f, 1.578665f},
    {5.972266f, 4.706852f, 5.445010f, 5.209927f, 5.320220f, 4.547237f, 5.020802f, 5.444004f,
     5.226681f, 5.683095f, 4.831436f, 5.286469f, 5.652043f, 5.367606f, 5.525084f, 4.730578f,
     4.805265f, 5.124013f, 5.530808f, 5.619001f, 5.103930f, 5.417670f, 5.269677f, 5.547194f,
     5.634698f, 5.235274f, 6.110351f, 5.511298f, 6.237273f, 4.879207f, 5.347008f, 5.405691f}};

constexpr LatentSpace texture_slat{
    "txt_dec",
    6,
    {3.501659f,  2.212398f, 2.226094f, .251093f,  -.026248f, -.687364f, .439898f,   -.928075f,
     .029398f,   -.339596f, -.869527f, 1.038479f, -.972385f, .126042f,  -1.129303f, .455149f,
     -1.209521f, 2.069067f, .544735f,  2.569128f, -.323407f, 2.293000f, -1.925608f, -1.217717f,
     1.213905f,  .971588f,  -.023631f, .106750f,  2.021786f, .250524f,  -.662387f,  -.768862f},
    {2.665652f, 2.743913f, 2.765121f, 2.595319f, 3.037293f, 2.291316f, 2.144656f, 2.911822f,
     2.969419f, 2.501689f, 2.154811f, 3.163343f, 2.621215f, 2.381943f, 3.186697f, 3.021588f,
     2.295916f, 3.234985f, 3.233086f, 2.260140f, 2.874801f, 2.810596f, 3.292720f, 2.674999f,
     2.680878f, 2.372054f, 2.451546f, 2.353556f, 2.995195f, 2.379849f, 2.786195f, 2.775190f}};

VaeOps::Features from_latent(VaeOps& ops, std::span<const float> samples, int rows,
                             const LatentSpace& space) {
    std::vector<float> features;
    features.reserve(samples.size());
    for (int i = 0; i < rows; ++i) {
        for (int c = 0; c < 32; ++c) {
            const float value = samples[c * rows + i] * space.scale[c] + space.mean[c];
            if (!std::isfinite(value)) throw std::invalid_argument("non-finite sparse latent");
            features.push_back(value);
        }
    }
    auto x = upload<float>(ops, features);
    return ops.linear(std::string(space.prefix) + ".from_latent", x.get(), rows, 32, 1024);
}

// Hash only the small initial support. All finer neighborhoods descend from these links.
VaeOps::Buffer<int> initial_map(VaeOps& ops, std::span<const Cell> cells, int side) {
    auto hash = [side](Cell p) { return (std::size_t(p.x) * side + p.y) * side + p.z; };
    std::unordered_map<Cell, int, decltype(hash)> index(cells.size() * 2, hash);
    for (int i = 0; i < int(cells.size()); ++i) {
        const Cell p = cells[i];
        if (p.x < 0 || p.x >= side || p.y < 0 || p.y >= side || p.z < 0 || p.z >= side)
            throw std::invalid_argument("sparse latent coordinate outside grid");
        if (!index.emplace(p, i).second) throw std::invalid_argument("duplicate sparse latent coordinate");
    }
    std::vector<int> map;
    map.reserve(cells.size() * 27);
    for (Cell p : cells) {
        for (int t = 0; t < 27; ++t) {
            auto it = index.find({p.x + t / 9 - 1, p.y + t / 3 % 3 - 1, p.z + t % 3 - 1});
            map.push_back(it == index.end() ? -1 : it->second);
        }
    }
    return upload<int>(ops, map);
}

struct Grid {
    int rows;
    VaeOps::Buffer<Cell> cells;
    VaeOps::Buffer<int> map;
    VaeOps::Features x;
};

void convnext(VaeOps& ops, const Grid& g, const std::string& name, int width) {
    auto h = ops.conv(name + ".conv", g.x.get(), g.rows, width, width, 0, g.map.get());
    ops.norm(name + ".norm", h.get(), g.rows, width, 1e-6f);
    h = ops.linear(name + ".mlp.0", h.get(), g.rows, width, width * 4, true);
    h = ops.linear(name + ".mlp.2", h.get(), g.rows, width * 4, width);
    add(g.rows * width, g.x.get(), h.get());
}

__global__ void mark_children(int n, const float* logits, const std::uint8_t* guide, int* offsets) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= n) return;
    if (guide) {
        offsets[i] = (guide[i / 8] >> (i & 7)) & 1;
        return;
    }
    const float s = logits[i];
    offsets[i] = s > 0.f;
    if (!isfinite(s)) atomicExch(offsets + n + 1, 1);
}

// Record the actual compacted slots, not a second thresholding of the shape predictions.
__global__ void pack_masks(int rows, const int* offsets, std::uint8_t* masks) {
    const int row = blockIdx.x * threads + threadIdx.x;
    if (row >= rows) return;
    int mask = 0;
    for (int bit = 0; bit < 8; ++bit) {
        const int i = row * 8 + bit;
        mask |= (offsets[i + 1] - offsets[i]) << bit;
    }
    masks[row] = static_cast<std::uint8_t>(mask);
}

// Each slot (parent * 8 + child code) owns the half-open interval [offset[i], offset[i+1]).
int compact(VaeOps& ops, int n, const float* logits, const std::uint8_t* guide, int* offsets) {
    check(cudaMemset(offsets + n, 0, 2 * sizeof(int))); // count sentinel and non-finite flag
    mark_children<<<blocks(n), threads>>>(n, logits, guide, offsets);
    check(cudaGetLastError());
    std::size_t bytes = 0;
    check(cub::DeviceScan::ExclusiveSum(nullptr, bytes, offsets, offsets, n + 1));
    auto scratch = ops.allocate<std::byte>(bytes);
    check(cub::DeviceScan::ExclusiveSum(scratch.get(), bytes, offsets, offsets, n + 1));
    int result[2];
    check(cudaMemcpy(result, offsets + n, sizeof(result), cudaMemcpyDeviceToHost));
    if (result[1]) throw std::runtime_error("non-finite shape subdivision");
    if (!result[0] && guide) throw std::invalid_argument("texture guide produced no cells");
    if (!result[0]) throw std::runtime_error("shape subdivision produced no cells");
    return result[0];
}

__global__ void subdivide(int n, const Cell* parents, const int* offsets, Cell* cells, int* slots) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= n || offsets[i] == offsets[i + 1]) return;
    const Cell p = parents[i / 8];
    const int row = offsets[i];
    cells[row] = {p.x * 2 + (i & 1), p.y * 2 + ((i >> 1) & 1), p.z * 2 + ((i >> 2) & 1)};
    if (slots) slots[row] = i;
}

__global__ void refine_map(int count, const int* parents, const int* slots, const int* offsets, int* map) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= count) return;
    const int slot = slots[i / 27], tap = i % 27;
    // Adding two to (child bit + signed displacement) makes the quotient the parent
    // tap in [0,2] and leaves the neighboring child's low bit unchanged.
    const int x = (slot & 1) + tap / 9 + 1;
    const int y = ((slot >> 1) & 1) + tap / 3 % 3 + 1;
    const int z = ((slot >> 2) & 1) + tap % 3 + 1;
    const int parent = parents[slot / 8 * 27 + x / 2 * 9 + y / 2 * 3 + z / 2];
    const int child = parent * 8 + (x & 1) + 2 * (y & 1) + 4 * (z & 1);
    map[i] = parent < 0 || offsets[child] == offsets[child + 1] ? -1 : offsets[child];
}

__global__ void gather(int count, int width, const int* slots, const float* packed, float* out) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i < count) out[i] = packed[slots[i / width] * width + i % width];
}

__global__ void add_skip(int count, float* out, const float* skip) {
    const int i = blockIdx.x * threads + threadIdx.x;
    // Each child gets 1/8 of the input channels; the output width is 1/2 of the input.
    if (i < count) out[i] += skip[i / 4];
}

using Masks = Subdivision::value_type;

void upsample(VaeOps& ops, Grid& g, const std::string& name, int width, bool stop, Masks* capture,
              const Masks* guide) {
    const int rows = g.rows, out = width / 2;
    VaeOps::Features logits;
    VaeOps::Buffer<std::uint8_t> masks;
    if (guide)
        masks = upload<std::uint8_t>(ops, *guide);
    else
        logits = ops.linear(name + ".to_subdiv", g.x.get(), rows, width, 8);
    auto offsets = ops.allocate<int>(rows * 8 + 2);
    const int next = compact(ops, rows * 8, logits.get(), masks.get(), offsets.get());
    if (capture) {
        // The scan consumed the logits. Reuse their storage to transfer just one byte per parent.
        auto* bits = reinterpret_cast<std::uint8_t*>(logits.get());
        pack_masks<<<blocks(rows), threads>>>(rows, offsets.get(), bits);
        check(cudaGetLastError());
        capture->resize(rows);
        check(cudaMemcpy(capture->data(), bits, rows, cudaMemcpyDeviceToHost));
    }
    logits.reset();
    masks.reset();
    auto cells = ops.allocate<Cell>(next);
    VaeOps::Buffer<int> slots;
    if (!stop) slots = ops.allocate<int>(next);
    subdivide<<<blocks(rows * 8), threads>>>(rows * 8, g.cells.get(), offsets.get(), cells.get(),
                                             slots.get());
    check(cudaGetLastError());
    g.cells = std::move(cells);
    g.rows = next;
    if (stop) return;

    auto unpack = [&](const float* packed, int channels) {
        const int count = next * channels;
        auto h = ops.allocate<float>(count);
        gather<<<blocks(count), threads>>>(count, channels, slots.get(), packed, h.get());
        check(cudaGetLastError());
        return h;
    };
    auto skip = unpack(g.x.get(), width / 8);
    ops.norm(name + ".norm1", g.x.get(), rows, width, 1e-6f, true);
    auto packed = ops.conv(name + ".conv1", g.x.get(), rows, width, out * 8, 0, g.map.get());
    g.x.reset();
    auto h = unpack(packed.get(), out);
    packed.reset();

    auto map = ops.allocate<int>(next * 27);
    refine_map<<<blocks(next * 27), threads>>>(next * 27, g.map.get(), slots.get(), offsets.get(), map.get());
    check(cudaGetLastError());
    g.map = std::move(map);
    slots.reset();
    offsets.reset();
    ops.norm("", h.get(), next, out, 1e-6f, true);
    g.x = ops.conv(name + ".conv2", h.get(), next, out, out, 0, g.map.get());
    add_skip<<<blocks(next * out), threads>>>(next * out, g.x.get(), skip.get());
    check(cudaGetLastError());
}

std::vector<Cell> decode_sparse(const Weights& vae, std::span<const Cell> cells,
                                std::span<const float> samples, int resolution, std::size_t budget,
                                std::vector<float>* values, Subdivision* capture, const Subdivision* guide) {
    constexpr int depth[] = {4, 16, 8, 4};
    if (resolution <= 0 || resolution % 16 || cells.empty() || cells.size() > (INT_MAX - threads) / 4096 ||
        samples.size() != cells.size() * 32)
        throw std::invalid_argument("invalid sparse latent grid or sample dimensions");
    const auto& space = guide ? texture_slat : shape_slat;
    const std::string prefix = space.prefix;
    VaeOps ops(vae, budget);
    const int rows = int(cells.size());
    Grid g{rows, upload(ops, cells), initial_map(ops, cells, resolution / 16),
           from_latent(ops, samples, rows, space)};
    int width = 1024;
    for (int stage = 0; stage < 4; ++stage) {
        // Each scanned child count is the next stage's required parent count.
        if (guide && (*guide)[stage].size() != std::size_t(g.rows))
            throw std::invalid_argument("texture guide parent count mismatch at stage " +
                                        std::to_string(stage));
        // The MLP and packed C2S convolution both expand to four times the stage width.
        if (g.rows > (INT_MAX - threads) / (4 * width)) throw std::runtime_error("sparse grid too large");
        const auto root = prefix + ".blocks." + std::to_string(stage) + ".";
        for (int j = 0; j < depth[stage]; ++j)
            convnext(ops, g, root + std::to_string(j), width);
        upsample(ops, g, root + std::to_string(depth[stage]), width, !values && stage == 3,
                 capture ? &(*capture)[stage] : nullptr, guide ? &(*guide)[stage] : nullptr);
        width /= 2;
    }
    g.map.reset();
    std::vector<Cell> result(g.rows);
    check(cudaMemcpy(result.data(), g.cells.get(), g.rows * sizeof(Cell), cudaMemcpyDeviceToHost));
    if (!values) return result;
    g.cells.reset();
    ops.norm("", g.x.get(), g.rows, width, 1e-5f);
    auto logits = ops.linear(prefix + ".output_layer", g.x.get(), g.rows, width, space.outputs);
    values->resize(g.rows * space.outputs);
    check(cudaMemcpy(values->data(), logits.get(), values->size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (float& value : *values) {
        if (!std::isfinite(value)) throw std::runtime_error("non-finite decoded " + prefix);
        if (guide) value = std::clamp(value * .5f + .5f, 0.f, 1.f);
    }
    return result;
}
} // namespace

Field decode_shape(const Weights& vae, std::span<const Cell> cells, std::span<const float> samples,
                   int resolution, bool coordinates_only, std::size_t budget, Subdivision* guide) {
    Field result;
    result.cells = decode_sparse(vae, cells, samples, resolution, budget,
                                 coordinates_only ? nullptr : &result.logits, guide, nullptr);
    return result;
}

MaterialField decode_texture(const Weights& vae, std::span<const Cell> cells, std::span<const float> samples,
                             const Subdivision& guide, int resolution, bool pixal, std::size_t budget) {
    MaterialField result;
    result.resolution = resolution;
    result.cells = decode_sparse(vae, cells, samples, resolution, budget, &result.values, nullptr, &guide);
    if (!pixal)
        for (auto& p : result.cells)
            p = {p.x, p.z, resolution - 1 - p.y};
    return result;
}
} // namespace pi3d
