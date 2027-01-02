#pragma once

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace pi3d {
// Each page holds the selected children of one complete producer tile. Offsets are borrowed.
class ChildTiles {
    struct Page {
        std::unique_ptr<float[]> data;
        int tile = 0;
        std::size_t used = 0;
    };
    static constexpr int bucket_rows = 256;
    std::span<const int> offsets;
    std::size_t width, page_size = 0, clock = 0;
    std::vector<Page> pages;
    std::vector<int> owner, head, next;

  public:
    ChildTiles(std::span<const int> offsets, int row_width, std::size_t cache_bytes)
        : offsets(offsets), width(row_width), head(offsets.size() - 1) {
        // Index only the first row of each bucket; most buckets lie wholly inside one tile.
        owner.reserve((std::size_t(offsets.back()) + bucket_rows - 1) / bucket_rows);
        for (int t = 0; t < static_cast<int>(head.size()); ++t) {
            page_size = std::max(page_size, (offsets[t + 1] - offsets[t]) * width);
            while (owner.size() * bucket_rows < std::size_t(offsets[t + 1])) owner.push_back(t);
        }
        if (page_size) {
            const auto count = std::max<std::size_t>(1, cache_bytes / (page_size * sizeof(float)));
            pages.resize(std::min(count, head.size()));
        }
    }

    template <class Produce> void read(std::span<const int> rows, float* dst, Produce produce) {
        if (rows.empty()) return;
        std::fill(head.begin(), head.end(), -1);
        if (next.size() < rows.size()) next.resize(rows.size());
        // Link destination positions by tile, preserving their order within each list.
        for (int i = static_cast<int>(rows.size()) - 1; i >= 0; --i) {
            const int row = rows[i];
            int t = owner[row / bucket_rows];
            if (row >= offsets[t + 1]) {
                const auto end = std::upper_bound(offsets.begin() + t + 1, offsets.end(), row);
                t = static_cast<int>(end - offsets.begin() - 1);
            }
            next[i] = std::exchange(head[t], i);
        }

        auto pack = [&](Page& page) {
            page.used = ++clock;
            const int first = offsets[page.tile];
            for (int i = head[page.tile]; i >= 0; i = next[i])
                std::memcpy(dst + i * width, page.data.get() + (rows[i] - first) * width, width * sizeof(float));
            head[page.tile] = -1;
        };
        // Consume all hits before a miss can evict any of them.
        for (auto& page : pages)
            if (page.used && head[page.tile] >= 0) pack(page);
        for (int t = 0; t < static_cast<int>(head.size()); ++t) {
            if (head[t] < 0) continue;
            auto& page = *std::min_element(pages.begin(), pages.end(),
                                           [](const Page& a, const Page& b) { return a.used < b.used; });
            if (!page.data) page.data = std::make_unique_for_overwrite<float[]>(page_size);
            page.used = 0;
            produce(t, page.data.get());
            page.tile = t;
            pack(page);
        }
    }
};
} // namespace pi3d
