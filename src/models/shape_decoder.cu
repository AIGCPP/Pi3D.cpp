#include "decoder.hpp"
#include "runtime/runtime.hpp"

#include "kernels/ops.hpp"
#include "kernels/vae_ops.hpp"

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
    std::unique_ptr<float[]> host;
};

// The residual MLP uses 16384-row products. Keep the same tail by re-reading the last full
// tile and committing only its new suffix; no row is added to the residual twice.
constexpr int row_tile = 16384;
template <class F> void stream_rows(VaeOps &ops, const float *src, int rows, int width, F apply) {
    const int tile = std::min(rows, row_tile);
    auto block = ops.allocate<float>(tile * width);
    for (int first = 0; first < rows;) {
        checkpoint();
        const int n = std::min(tile, rows - first);
        const int base = first - (tile - n);
        check(cudaMemcpy(block.get(), src + std::size_t(base) * width, tile * width * sizeof(float),
                         cudaMemcpyHostToDevice));
        apply(base, tile, tile - n, block.get());
        first += n;
    }
}

void convnext(VaeOps &ops, const Grid &g, const std::string &name, int width) {
    if (g.host) {
        // The convolution still needs arbitrary rows of the original residual until its last patch.
        auto hidden = std::make_unique_for_overwrite<float[]>(std::size_t(g.rows) * width);
        ops.stream_conv(name + ".conv", g.host.get(), g.rows, width, width, g.map.get(), {}, {},
                        [&](int first, int n, float *block) {
                            ops.norm(name + ".norm", block, n, width, 1e-6f);
                            check(cudaMemcpy(hidden.get() + std::size_t(first) * width, block,
                                             n * width * sizeof(float), cudaMemcpyDeviceToHost));
                        });
        auto dst = ops.allocate<float>(std::min(g.rows, row_tile) * width);
        stream_rows(ops, hidden.get(), g.rows, width, [&](int base, int tile, int overlap, float *block) {
            auto *residual = g.host.get() + std::size_t(base) * width;
            check(cudaMemcpy(dst.get(), residual, tile * width * sizeof(float), cudaMemcpyHostToDevice));
            ops.residual_mlp(name + ".mlp", block, dst.get(), tile, width);
            check(cudaMemcpy(residual + overlap * width, dst.get() + overlap * width,
                             (tile - overlap) * width * sizeof(float), cudaMemcpyDeviceToHost));
        });
        return;
    }
    auto h = ops.conv(name + ".conv", g.x.get(), g.rows, width, width, 0, g.map.get());
    ops.norm(name + ".norm", h.get(), g.rows, width, 1e-6f);
    ops.residual_mlp(name + ".mlp", h.get(), g.x.get(), g.rows, width);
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

// Only the sparse feature tables spill to pageable RAM. Keep maps, scans and products on the
// device. Consume the last convolution immediately: its full output can itself exceed 8 GiB.
void stream_upsample(VaeOps &ops, Grid &g, const std::string &name, int rows, int width,
                     VaeOps::Refinement children, const LatentSpace &space, std::vector<float> *output) {
    const int next = g.rows, out = width / 2;
    auto parents = std::move(g.host);
    const auto size = std::size_t(rows) * width;
    if (!parents) {
        parents = std::make_unique_for_overwrite<float[]>(size);
        check(cudaMemcpy(parents.get(), g.x.get(), size * sizeof(float), cudaMemcpyDeviceToHost));
        g.x.reset();
    }
    const auto count = std::size_t(next) * out;
    // Fetch only the unnormalized parent channels selected by this batch's subdivision slots.
    std::vector<int> slots;
    std::vector<float> skip;
    const int slice = width / 8;
    VaeOps::Features device_skip;
    const std::string head = std::string(space.prefix) + ".output_layer";
    auto emit = [&](int first, int n, float *block) {
        if (int(slots.size()) < n) {
            slots.resize(n);
            skip.resize(n * slice);
            device_skip = ops.allocate<float>(skip.size());
        }
        check(cudaMemcpy(slots.data(), children.slots + first, n * sizeof(int), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i)
            std::copy_n(parents.get() + std::size_t(slots[i]) * slice, slice, skip.data() + i * slice);
        check(cudaMemcpy(device_skip.get(), skip.data(), n * slice * sizeof(float), cudaMemcpyHostToDevice));
        add_skip<<<blocks(n * out), threads>>>(n * out, block, device_skip.get());
        check(cudaGetLastError());
        if (!output) {
            check(cudaMemcpy(g.host.get() + std::size_t(first) * out, block, n * out * sizeof(float),
                             cudaMemcpyDeviceToHost));
            return;
        }
        ops.norm("", block, n, out, 1e-5f);
        // A short final projection can select a different reduction in cuBLAS. Keep the
        // first tile's product shape and discard the padding, never any live cells.
        const int tile = static_cast<int>(slots.size());
        VaeOps::Features padded;
        if (n < tile) {
            padded = ops.allocate<float>(tile * out);
            check(cudaMemcpy(padded.get(), block, n * out * sizeof(float), cudaMemcpyDeviceToDevice));
            check(cudaMemset(padded.get() + n * out, 0, (tile - n) * out * sizeof(float)));
            block = padded.get();
        }
        auto logits = ops.linear(head, block, tile, out, space.outputs);
        check(cudaMemcpy(output->data() + std::size_t(first) * space.outputs, logits.get(),
                         n * space.outputs * sizeof(float), cudaMemcpyDeviceToHost));
    };
    // A pair of 96 MiB patch and input tiles per convolution, plus filters, packed children
    // and the output projection. Tighter caps must still be able to run one convolution at a time.
    if (output && ops.available() >= (448u << 20)) {
        output->resize(std::size_t(next) * space.outputs);
        ops.stream_final(name, parents.get(), rows, width, next, g.map.get(), children, emit);
        return;
    }
    auto normalized = std::make_unique_for_overwrite<float[]>(size);
    stream_rows(ops, parents.get(), rows, width, [&](int base, int tile, int overlap, float *block) {
        ops.norm(name + ".norm1", block, tile, width, 1e-6f, true);
        check(cudaMemcpy(normalized.get() + std::size_t(base + overlap) * width, block + overlap * width,
                         (tile - overlap) * width * sizeof(float), cudaMemcpyDeviceToHost));
    });
    auto hidden = std::make_unique_for_overwrite<float[]>(count);
    ops.stream_conv(name + ".conv1", normalized.get(), rows, width, out * 8, g.map.get(),
                    {next, children.offsets}, {}, [&](int first, int n, float *block) {
                        ops.norm("", block, n, out, 1e-6f, true);
                        check(cudaMemcpy(hidden.get() + std::size_t(first) * out, block,
                                         n * out * sizeof(float), cudaMemcpyDeviceToHost));
                    });
    normalized.reset();
    if (output) {
        output->resize(std::size_t(next) * space.outputs);
    } else {
        g.map = ops.refine_map(next, g.map.get(), children);
        g.host = std::make_unique_for_overwrite<float[]>(count);
    }
    ops.stream_conv(name + ".conv2", hidden.get(), next, out, out, g.map.get(), {},
                    output ? children : VaeOps::Refinement{}, emit);
}

void upsample(VaeOps &ops, Grid &g, const std::string &name, int width, bool last, std::vector<float> *values,
              const LatentSpace &space, Masks *capture, const Masks *guide) {
    const bool stop = last && !values;
    const int rows = g.rows, out = width / 2;
    VaeOps::Features logits;
    VaeOps::Buffer<std::uint8_t> masks;
    if (guide) {
        masks = upload<std::uint8_t>(ops, *guide);
    } else if (g.host) {
        logits = ops.allocate<float>(rows * 8);
        stream_rows(ops, g.host.get(), rows, width, [&](int base, int tile, int overlap, float* block) {
            auto part = ops.linear(name + ".to_subdiv", block, tile, width, 8);
            check(cudaMemcpy(logits.get() + (base + overlap) * 8, part.get() + overlap * 8,
                             (tile - overlap) * 8 * sizeof(float), cudaMemcpyDeviceToDevice));
        });
    } else {
        logits = ops.linear(name + ".to_subdiv", g.x.get(), rows, width, 8);
    }
    auto offsets = ops.allocate<int>(rows * 8 + 2);
    const int next = compact(ops, rows * 8, logits.get(), masks.get(), offsets.get());
    if (!last && next > (INT_MAX - threads) / 27) throw std::runtime_error("sparse grid too large");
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

    // Plan before normalizing x: both the skip and the streamed path need its original values.
    // Resident convolution can shrink to one patch. Keep that path when a small grid fits
    // alongside the 432 MiB first filter but a full streamed tile would not.
    const auto features = std::size_t(next) * out;
    const auto skip_bytes = features / 4 * sizeof(float);
    const auto first_peak =
        (features + std::size_t(out * 8) * (27 * width + 1) + 27 * width + out * 8) * sizeof(float) +
        skip_bytes;
    const auto freed = std::size_t(rows) * width * sizeof(float);
    const auto map_bytes = last ? 0 : std::size_t(next) * 27 * sizeof(int);
    const auto old_indices = last ? 0 : (std::size_t(rows) * (27 + 8) + 2 + next) * sizeof(int);
    const auto refine_peak = features * sizeof(float) + skip_bytes + map_bytes;
    const auto second_peak =
        refine_peak + (features + std::size_t(out) * (27 * out + 1) + 27 * out) * sizeof(float);
    if (g.host || features > INT_MAX - threads || first_peak > ops.available() ||
        refine_peak > ops.available() + freed || second_peak > ops.available() + freed + old_indices) {
        stream_upsample(ops, g, name, rows, width, {slots.get(), offsets.get()}, space,
                        last ? values : nullptr);
        return;
    }

    const int count = next * (width / 8);
    auto skip = ops.allocate<float>(count);
    gather<<<blocks(count), threads>>>(count, width / 8, slots.get(), g.x.get(), skip.get());
    check(cudaGetLastError());
    // Near the limit the full feature tables fit but cuBLAS would see shorter patch products.
    // Park just the skip until both convolutions finish if that restores the original tiling.
    const auto first_full = first_peak + (std::min<std::size_t>(rows, VaeOps::patch_rows(width)) - 1) *
                                            (27 * width + out * 8) * sizeof(float);
    const auto second_full = second_peak + (std::min<std::size_t>(next, VaeOps::patch_rows(out)) - 1) *
                                              27 * out * sizeof(float);
    const auto room = ops.available() + skip_bytes;
    const auto second_room = room + freed + old_indices;
    std::unique_ptr<float[]> parked;
    if ((first_full > room || second_full > second_room) && first_full <= room + skip_bytes &&
        second_full <= second_room + skip_bytes) {
        parked = std::make_unique_for_overwrite<float[]>(count);
        check(cudaMemcpy(parked.get(), skip.get(), skip_bytes, cudaMemcpyDeviceToHost));
        skip.reset();
    }
    ops.norm(name + ".norm1", g.x.get(), rows, width, 1e-6f, true);
    auto h =
        ops.conv(name + ".conv1", g.x.get(), rows, width, out * 8, 0, g.map.get(), {next, offsets.get()});
    g.x.reset();

    // Only the final conv2 consumes the finest neighborhood, so never materialize that map.
    VaeOps::Refinement children{slots.get(), offsets.get()};
    if (!last) {
        g.map = ops.refine_map(next, g.map.get(), children);
        children = {};
        slots.reset();
        offsets.reset();
    }
    ops.norm("", h.get(), next, out, 1e-6f, true);
    g.x = ops.conv(name + ".conv2", h.get(), next, out, out, 0, g.map.get(), {}, children);
    if (parked) {
        h.reset();
        skip = ops.allocate<float>(count);
        check(cudaMemcpy(skip.get(), parked.get(), skip_bytes, cudaMemcpyHostToDevice));
    }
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
           from_latent(ops, samples, rows, space), {}};
    int width = 1024;
    for (int stage = 0; stage < 4; ++stage) {
        // Each scanned child count is the next stage's required parent count.
        if (guide && (*guide)[stage].size() != std::size_t(g.rows))
            throw std::invalid_argument("texture guide parent count mismatch at stage " +
                                        std::to_string(stage));
        const auto root = prefix + ".blocks." + std::to_string(stage) + ".";
        for (int j = 0; j < depth[stage]; ++j) {
            checkpoint();
            convnext(ops, g, root + std::to_string(j), width);
        }
        upsample(ops, g, root + std::to_string(depth[stage]), width, stage == 3, values, space,
                 capture ? &(*capture)[stage] : nullptr, guide ? &(*guide)[stage] : nullptr);
        width /= 2;
    }
    g.map.reset();
    std::vector<Cell> result(g.rows);
    check(cudaMemcpy(result.data(), g.cells.get(), g.rows * sizeof(Cell), cudaMemcpyDeviceToHost));
    if (!values) return result;
    g.cells.reset();
    if (g.x) {
        ops.norm("", g.x.get(), g.rows, width, 1e-5f);
        auto logits = ops.linear(prefix + ".output_layer", g.x.get(), g.rows, width, space.outputs);
        values->resize(std::size_t(g.rows) * space.outputs);
        check(
            cudaMemcpy(values->data(), logits.get(), values->size() * sizeof(float), cudaMemcpyDeviceToHost));
    }
    for (float &value : *values) {
        if (!std::isfinite(value)) throw std::runtime_error("non-finite decoded " + prefix);
        if (guide) value = std::clamp(value * .5f + .5f, 0.f, 1.f);
    }
    return result;
}
} // namespace

Field decode_shape(const Weights& vae, std::span<const Cell> cells, std::span<const float> samples,
                   int resolution, bool coordinates_only, std::size_t budget, Subdivision* guide) {
    Field result;
    Subdivision captured;
    result.cells =
        decode_sparse(vae, cells, samples, resolution, budget, coordinates_only ? nullptr : &result.logits,
                      guide ? &captured : nullptr, nullptr);
    if (guide) *guide = std::move(captured);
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
