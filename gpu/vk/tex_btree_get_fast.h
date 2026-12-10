// (longshot) Wave 16A (RX_VK_TEX_BTREE_GET_FAST): 2-level 128-entry Chunked B-Trees for
// GpuWriteHistory and gpu_owned, plus an L1d-resident 64x2 POD TexGetMemo.
// Pure C++20 header with zero Vulkan dependency.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "gpu_write_history.h"

namespace mkwvk {

struct Texture;

class GpuWriteHistoryBTree;

namespace detail {
inline void gwh_sync_from_bridge(GpuWriteHistoryBTree& dst, const GpuWriteHistory& src);
inline void gwh_sync_to_bridge(const GpuWriteHistoryBTree& src, GpuWriteHistory& dst);
template <auto, auto, auto, auto, auto, auto, auto, auto, auto>
struct LegacyBridgeImpl;
}  // namespace detail

class GpuWriteHistoryBTree {
public:
    static constexpr std::size_t max_ranges = 65536;
    static constexpr std::size_t kLeafCap = 128;
    static constexpr std::size_t kLeafHalf = 64;

    struct PendingRange {
        uint64_t lo = 0;
        uint64_t hi = 0;
    };
    struct PendingBatch {
        uint64_t value = 0;
        std::vector<PendingRange> ranges;
    };
    struct FinishedSpan {
        uint64_t lo = 0;
        uint64_t end = 0;
        uint64_t value = 0;
    };
    struct FinishedLeaf {
        uint64_t min_lo = 0;
        uint16_t count = 0;
        FinishedSpan items[kLeafCap]{};
    };

    using Position = std::tuple<uint64_t, uint64_t, uint64_t>;  // timeline, segment, order within segment
    struct ImageEntry {
        uint64_t lo = 0;
        uint32_t id = 0;
        uint64_t end = 0;
        uint64_t first_write = 0;
        Position draw{};
        Position write{};
    };
    struct ImageIndex {
        std::vector<ImageEntry> ranges;  // sorted by (lo, id)
        uint64_t longest = 0;
        uint64_t max_end = 0;
    };

private:
    std::vector<PendingBatch> pending;
    std::vector<std::vector<PendingRange>> range_pool;
    std::vector<FinishedLeaf> leaves;
    std::size_t total_finished = 0;
    std::size_t pending_ranges = 0;
    uint64_t overflow_first = UINT64_MAX;
    uint64_t overflow_last = 0;
    uint64_t finished_floor = 0;
    uint64_t completed = 0;
    std::array<ImageIndex, 4> images{};
    uint64_t sequence = 0;

    static unsigned size_class(uint64_t size) {
        if (size <= 65536) return 0;
        if (size <= (4ull << 20)) return 1;
        if (size <= (256ull << 20)) return 2;
        return 3;
    }

    static bool image_less(const ImageEntry& e, const std::pair<uint64_t, uint32_t>& key) {
        return e.lo < key.first || (e.lo == key.first && e.id < key.second);
    }

    void note_images(uint64_t lo, uint64_t hi, const Position& write) {
        for (auto& index : images) {
            if (index.ranges.empty() || hi <= index.ranges.front().lo || lo >= index.max_end) continue;
            const uint64_t start = lo < index.longest ? 0 : lo - index.longest + 1;
            if (index.ranges.back().lo < start) continue;
            auto it = std::lower_bound(index.ranges.begin(), index.ranges.end(), start,
                                       [](const ImageEntry& e, uint64_t s) { return e.lo < s; });
            for (; it != index.ranges.end() && it->lo < hi; ++it) {
                if (lo >= it->end) continue;
                // (2026-11-21, base PS5: preserve gpu_write_history.h's partial-write guard for sky clouds / Temple of Time light shafts)
                static const bool partial_replaces = [] {
                    const char* e = std::getenv("RX_VK_DRAWN_PARTIAL_WRITE");
                    return e && *e && *e != '0';
                }();
                const bool whole = lo <= it->lo && hi >= it->end;
                if (!whole && !partial_replaces) continue;
                it->write = std::max(it->write, write);
                const auto value = std::get<0>(write);
                if (it->draw < write && (!it->first_write || value < it->first_write))
                    it->first_write = value;
            }
        }
    }

    std::pair<std::size_t, uint16_t> insert_in_leaf(std::size_t li, uint16_t pos, const FinishedSpan& s) {
        FinishedLeaf& lf = leaves[li];
        if (pos < lf.count)
            std::memmove(lf.items + pos + 1, lf.items + pos, (lf.count - pos) * sizeof(FinishedSpan));
        lf.items[pos] = s;
        ++lf.count;
        lf.min_lo = lf.items[0].lo;
        ++total_finished;
        if (lf.count == kLeafCap) {
            FinishedLeaf right;
            right.count = static_cast<uint16_t>(kLeafHalf);
            std::memcpy(right.items, lf.items + kLeafHalf, kLeafHalf * sizeof(FinishedSpan));
            right.min_lo = right.items[0].lo;
            lf.count = static_cast<uint16_t>(kLeafHalf);
            leaves.insert(leaves.begin() + static_cast<std::ptrdiff_t>(li + 1), right);
            if (static_cast<std::size_t>(pos) + 1 >= kLeafHalf)
                return {li + 1, static_cast<uint16_t>(pos + 1 - kLeafHalf)};
        }
        return {li, static_cast<uint16_t>(pos + 1)};
    }

    void trim_finished() {
        while (total_finished > max_ranges) {
            const std::size_t excess = total_finished - max_ranges;
            FinishedLeaf& front = leaves.front();
            if (excess >= front.count) {
                for (uint16_t i = 0; i < front.count; ++i)
                    finished_floor = std::max(finished_floor, front.items[i].value);
                total_finished -= front.count;
                leaves.erase(leaves.begin());
            } else {
                const uint16_t drop = static_cast<uint16_t>(excess);
                for (uint16_t i = 0; i < drop; ++i)
                    finished_floor = std::max(finished_floor, front.items[i].value);
                std::memmove(front.items, front.items + drop, (front.count - drop) * sizeof(FinishedSpan));
                front.count = static_cast<uint16_t>(front.count - drop);
                front.min_lo = front.items[0].lo;
                total_finished -= drop;
            }
        }
    }

    void publish(uint64_t lo, uint64_t hi, uint64_t value) {
        if (leaves.empty()) {
            FinishedLeaf lf;
            lf.min_lo = lo;
            lf.count = 1;
            lf.items[0] = FinishedSpan{lo, hi, value};
            leaves.push_back(lf);
            total_finished = 1;
            return;
        }

        auto lit = std::upper_bound(leaves.begin(), leaves.end(), lo,
                                    [](uint64_t v, const FinishedLeaf& lf) { return v < lf.min_lo; });
        std::size_t li = 0;
        uint16_t idx = 0;
        if (lit != leaves.begin()) {
            li = static_cast<std::size_t>(lit - leaves.begin() - 1);
            const auto& lf0 = leaves[li];
            auto iit = std::lower_bound(lf0.items, lf0.items + lf0.count, lo,
                                        [](const FinishedSpan& s, uint64_t v) { return s.lo < v; });
            idx = static_cast<uint16_t>(iit - lf0.items);
            if (idx == lf0.count && li + 1 < leaves.size()) {
                ++li;
                idx = 0;
            }
        }

        const bool has_prev = (li > 0 || idx > 0);
        std::size_t pli = 0;
        uint16_t pidx = 0;
        bool absorb_prev = false;
        if (has_prev) {
            pli = idx > 0 ? li : li - 1;
            pidx = idx > 0 ? static_cast<uint16_t>(idx - 1) : static_cast<uint16_t>(leaves[pli].count - 1);
            FinishedSpan& p = leaves[pli].items[pidx];
            if (p.end > hi) {
                if (p.value == value) return;
                const FinishedSpan tail{hi, p.end, p.value};
                p.end = lo;
                auto [nli, nidx] = insert_in_leaf(pli, static_cast<uint16_t>(pidx + 1), FinishedSpan{lo, hi, value});
                insert_in_leaf(nli, nidx, tail);
                trim_finished();
                return;
            }
            if (p.end > lo) {
                if (p.value == value) {
                    lo = p.lo;
                    absorb_prev = true;
                } else {
                    p.end = lo;
                }
            } else if (p.end == lo && p.value == value) {
                lo = p.lo;
                absorb_prev = true;
            }
        }

        if (li < leaves.size() && idx < leaves[li].count) {
            FinishedLeaf& lf = leaves[li];
            uint16_t j = idx;
            while (j < lf.count && lf.items[j].lo < hi && lf.items[j].end <= hi) ++j;
            if (j < lf.count) {
                if (lf.items[j].lo < hi) {
                    if (lf.items[j].value == value) {
                        hi = lf.items[j].end;
                        ++j;
                    } else {
                        lf.items[j].lo = hi;
                    }
                } else if (lf.items[j].lo == hi && lf.items[j].value == value) {
                    hi = lf.items[j].end;
                    ++j;
                }
                if (j > idx) {
                    const uint16_t rem = static_cast<uint16_t>(lf.count - j);
                    total_finished -= (j - idx);
                    if (idx == 0 && rem == 0) {
                        leaves.erase(leaves.begin() + static_cast<std::ptrdiff_t>(li));
                    } else {
                        if (rem > 0)
                            std::memmove(lf.items + idx, lf.items + j, rem * sizeof(FinishedSpan));
                        lf.count = static_cast<uint16_t>(idx + rem);
                        lf.min_lo = lf.items[0].lo;
                    }
                }
            } else {
                total_finished -= (lf.count - idx);
                std::size_t next_li;
                if (idx == 0) {
                    leaves.erase(leaves.begin() + static_cast<std::ptrdiff_t>(li));
                    next_li = li;
                } else {
                    lf.count = idx;
                    next_li = li + 1;
                }
                std::size_t end_li = next_li;
                while (end_li < leaves.size() && leaves[end_li].items[leaves[end_li].count - 1].end <= hi) {
                    total_finished -= leaves[end_li].count;
                    ++end_li;
                }
                if (end_li > next_li)
                    leaves.erase(leaves.begin() + static_cast<std::ptrdiff_t>(next_li),
                                 leaves.begin() + static_cast<std::ptrdiff_t>(end_li));
                if (next_li < leaves.size()) {
                    FinishedLeaf& nf = leaves[next_li];
                    uint16_t k = 0;
                    while (k < nf.count && nf.items[k].lo < hi && nf.items[k].end <= hi) ++k;
                    if (k < nf.count) {
                        if (nf.items[k].lo < hi) {
                            if (nf.items[k].value == value) {
                                hi = nf.items[k].end;
                                ++k;
                            } else {
                                nf.items[k].lo = hi;
                            }
                        } else if (nf.items[k].lo == hi && nf.items[k].value == value) {
                            hi = nf.items[k].end;
                            ++k;
                        }
                    }
                    if (k > 0) {
                        total_finished -= k;
                        if (k == nf.count) {
                            leaves.erase(leaves.begin() + static_cast<std::ptrdiff_t>(next_li));
                        } else {
                            std::memmove(nf.items, nf.items + k, (nf.count - k) * sizeof(FinishedSpan));
                            nf.count = static_cast<uint16_t>(nf.count - k);
                            nf.min_lo = nf.items[0].lo;
                        }
                    }
                }
            }
        }

        if (absorb_prev) {
            leaves[pli].items[pidx] = FinishedSpan{lo, hi, value};
        } else if (li < leaves.size()) {
            insert_in_leaf(li, idx, FinishedSpan{lo, hi, value});
        } else if (leaves.empty()) {
            FinishedLeaf lf;
            lf.min_lo = lo;
            lf.count = 1;
            lf.items[0] = FinishedSpan{lo, hi, value};
            leaves.push_back(lf);
            total_finished = 1;
        } else {
            insert_in_leaf(leaves.size() - 1, leaves.back().count, FinishedSpan{lo, hi, value});
        }
        trim_finished();
    }

    PendingBatch& get_batch(uint64_t value) {
        if (!pending.empty() && pending.back().value == value) return pending.back();
        std::vector<PendingRange> recycled;
        if (!range_pool.empty()) {
            recycled = std::move(range_pool.back());
            range_pool.pop_back();
            recycled.clear();
        }
        if (pending.empty() || pending.back().value < value) {
            pending.push_back(PendingBatch{value, std::move(recycled)});
            return pending.back();
        }
        auto it = std::lower_bound(pending.begin(), pending.end(), value,
                                   [](const PendingBatch& b, uint64_t v) { return b.value < v; });
        if (it != pending.end() && it->value == value) {
            if (range_pool.size() < 64) range_pool.push_back(std::move(recycled));
            return *it;
        }
        it = pending.insert(it, PendingBatch{value, std::move(recycled)});
        return *it;
    }

    template <auto, auto, auto, auto, auto, auto, auto, auto, auto>
    friend struct detail::LegacyBridgeImpl;

public:
    void watch(uint32_t id, uint64_t lo, uint64_t hi) {
        if (!id || lo >= hi) return;
        auto& index = images[size_class(hi - lo)];
        const std::pair<uint64_t, uint32_t> key{lo, id};
        auto it = std::lower_bound(index.ranges.begin(), index.ranges.end(), key, image_less);
        if (it == index.ranges.end() || it->lo != lo || it->id != id)
            index.ranges.insert(it, ImageEntry{lo, id, hi, 0, {}, {}});
        index.longest = std::max(index.longest, hi - lo);
        index.max_end = std::max(index.max_end, hi);
    }

    void drew(uint32_t id, uint64_t lo, uint64_t hi, uint64_t value, uint64_t segment = 0) {
        if (!id || lo >= hi) return;
        auto& ranges = images[size_class(hi - lo)].ranges;
        const std::pair<uint64_t, uint32_t> key{lo, id};
        auto it = std::lower_bound(ranges.begin(), ranges.end(), key, image_less);
        if (it == ranges.end() || it->lo != lo || it->id != id) return;
        const Position draw{value, segment, ++sequence};
        if (draw < it->draw) return;
        it->draw = draw;
        it->first_write = it->write > draw ? std::get<0>(it->write) : 0;
    }

    void forget(uint32_t id, uint64_t lo, uint64_t hi) {
        if (!id || lo >= hi) return;
        auto& ranges = images[size_class(hi - lo)].ranges;
        const std::pair<uint64_t, uint32_t> key{lo, id};
        auto it = std::lower_bound(ranges.begin(), ranges.end(), key, image_less);
        if (it != ranges.end() && it->lo == lo && it->id == id) ranges.erase(it);
    }

    void record(uint64_t lo, uint64_t hi, uint64_t value, uint64_t segment = 0) {
        if (lo >= hi) return;
        note_images(lo, hi, Position{value, segment, ++sequence});
        if (pending_ranges == max_ranges) {
            overflow_first = std::min(overflow_first, value);
            overflow_last = std::max(overflow_last, value);
            return;
        }
        auto& vr = get_batch(value).ranges;
        if (vr.empty()) {
            vr.push_back(PendingRange{lo, hi});
            ++pending_ranges;
            return;
        }
        PendingRange& back = vr.back();
        if (lo > back.hi) {
            vr.push_back(PendingRange{lo, hi});
            ++pending_ranges;
            return;
        }
        if (lo >= back.lo) {
            if (hi > back.hi) back.hi = hi;
            return;
        }
        auto it = std::upper_bound(vr.begin(), vr.end(), lo,
                                   [](uint64_t v, const PendingRange& r) { return v < r.lo; });
        if (it != vr.begin()) {
            auto prev = std::prev(it);
            if (prev->hi >= hi) return;
            if (prev->hi >= lo) {
                lo = prev->lo;
                const std::size_t dst = static_cast<std::size_t>(prev - vr.begin());
                std::size_t scan = dst + 1;
                while (scan < vr.size() && vr[scan].lo <= hi) {
                    hi = std::max(hi, vr[scan].hi);
                    ++scan;
                }
                vr[dst].hi = hi;
                const std::size_t merged_out = scan - (dst + 1);
                if (merged_out > 0) {
                    vr.erase(vr.begin() + static_cast<std::ptrdiff_t>(dst + 1),
                             vr.begin() + static_cast<std::ptrdiff_t>(scan));
                    pending_ranges -= merged_out;
                }
                return;
            }
        }
        const std::size_t pos = static_cast<std::size_t>(it - vr.begin());
        std::size_t scan = pos;
        while (scan < vr.size() && vr[scan].lo <= hi) {
            hi = std::max(hi, vr[scan].hi);
            ++scan;
        }
        if (scan > pos) {
            vr[pos].lo = lo;
            vr[pos].hi = hi;
            const std::size_t merged_out = scan - (pos + 1);
            if (merged_out > 0) {
                vr.erase(vr.begin() + static_cast<std::ptrdiff_t>(pos + 1),
                         vr.begin() + static_cast<std::ptrdiff_t>(scan));
                pending_ranges -= merged_out;
            }
        } else {
            vr.insert(vr.begin() + static_cast<std::ptrdiff_t>(pos), PendingRange{lo, hi});
            ++pending_ranges;
        }
    }

    void complete(uint64_t value) {
        completed = std::max(value, completed);
        if (overflow_first <= value && overflow_first <= overflow_last) {
            finished_floor = std::max(finished_floor, std::min(value, overflow_last));
            if (value >= overflow_last) {
                overflow_first = UINT64_MAX;
                overflow_last = 0;
            } else {
                overflow_first = value + 1;
            }
        }
        std::size_t bi = 0;
        for (; bi < pending.size() && pending[bi].value <= value; ++bi) {
            const uint64_t batch_val = pending[bi].value;
            for (const auto& r : pending[bi].ranges) publish(r.lo, r.hi, batch_val);
            pending_ranges -= pending[bi].ranges.size();
            pending[bi].ranges.clear();
            if (range_pool.size() < 64) range_pool.push_back(std::move(pending[bi].ranges));
        }
        if (bi > 0) pending.erase(pending.begin(), pending.begin() + static_cast<std::ptrdiff_t>(bi));
    }

    uint64_t newest(uint64_t lo, uint64_t hi, uint32_t drawn_id = 0) const {
        if (lo >= hi) return 0;
        if (drawn_id) {
            const auto& ranges = images[size_class(hi - lo)].ranges;
            const std::pair<uint64_t, uint32_t> key{lo, drawn_id};
            auto it = std::lower_bound(ranges.begin(), ranges.end(), key, image_less);
            if (it == ranges.end() || it->lo != lo || it->id != drawn_id || it->first_write > completed) return 0;
            return it->first_write;
        }
        uint64_t res = finished_floor;
        if (leaves.empty()) return res;
        auto lit = std::upper_bound(leaves.begin(), leaves.end(), lo,
                                    [](uint64_t v, const FinishedLeaf& lf) { return v < lf.min_lo; });
        std::size_t li = lit == leaves.begin() ? 0 : static_cast<std::size_t>(lit - leaves.begin() - 1);
        const FinishedLeaf& lf0 = leaves[li];
        auto iit = std::upper_bound(lf0.items, lf0.items + lf0.count, lo,
                                    [](uint64_t v, const FinishedSpan& s) { return v < s.lo; });
        uint16_t idx = static_cast<uint16_t>(iit - lf0.items);
        if (idx > 0) {
            --idx;
        } else if (li > 0) {
            --li;
            idx = static_cast<uint16_t>(leaves[li].count - 1);
        }
        for (; li < leaves.size(); ++li, idx = 0) {
            const FinishedLeaf& lf = leaves[li];
            if (lf.min_lo >= hi) break;
            for (uint16_t j = idx; j < lf.count; ++j) {
                const FinishedSpan& s = lf.items[j];
                if (s.lo >= hi) return res;
                if (lo < s.end) res = std::max(res, s.value);
            }
        }
        return res;
    }

    void sync_from(const GpuWriteHistory& src) { detail::gwh_sync_from_bridge(*this, src); }
    void sync_to(GpuWriteHistory& dst) const { detail::gwh_sync_to_bridge(*this, dst); }

    std::size_t finished_size() const { return total_finished; }
    std::size_t leaf_count() const { return leaves.size(); }
};

namespace detail {
template <
    auto PendingPtr,
    auto FinishedPtr,
    auto PendingRangesPtr,
    auto OverflowFirstPtr,
    auto OverflowLastPtr,
    auto FinishedFloorPtr,
    auto CompletedPtr,
    auto ImagesPtr,
    auto SequencePtr>
struct LegacyBridgeImpl {
    friend void gwh_sync_from_bridge(GpuWriteHistoryBTree& dst, const GpuWriteHistory& src) {
        dst.pending.clear();
        for (const auto& [val, rmap] : src.*PendingPtr) {
            GpuWriteHistoryBTree::PendingBatch b;
            b.value = val;
            b.ranges.reserve(rmap.size());
            for (const auto& [lo, hi] : rmap) b.ranges.push_back({lo, hi});
            dst.pending.push_back(std::move(b));
        }
        dst.pending_ranges = src.*PendingRangesPtr;
        dst.overflow_first = src.*OverflowFirstPtr;
        dst.overflow_last = src.*OverflowLastPtr;
        dst.finished_floor = src.*FinishedFloorPtr;
        dst.completed = src.*CompletedPtr;
        dst.sequence = src.*SequencePtr;

        dst.leaves.clear();
        const auto& fin = src.*FinishedPtr;
        dst.total_finished = fin.size();
        if (!fin.empty()) {
            GpuWriteHistoryBTree::FinishedLeaf cur{};
            for (const auto& [lo, sp] : fin) {
                if (cur.count == GpuWriteHistoryBTree::kLeafHalf) {
                    dst.leaves.push_back(cur);
                    cur = GpuWriteHistoryBTree::FinishedLeaf{};
                }
                if (cur.count == 0) cur.min_lo = lo;
                cur.items[cur.count++] = {lo, sp.end, sp.value};
            }
            if (cur.count > 0) dst.leaves.push_back(cur);
        }

        const auto& simgs = src.*ImagesPtr;
        for (std::size_t i = 0; i < 4; ++i) {
            auto& di = dst.images[i];
            di.ranges.clear();
            di.longest = simgs[i].longest;
            di.max_end = 0;
            di.ranges.reserve(simgs[i].ranges.size());
            for (const auto& [k, img] : simgs[i].ranges) {
                di.ranges.push_back({k.first, k.second, img.end, img.first_write, img.draw, img.write});
                di.max_end = std::max(di.max_end, img.end);
            }
        }
    }

    friend void gwh_sync_to_bridge(const GpuWriteHistoryBTree& src, GpuWriteHistory& dst) {
        auto& dp = dst.*PendingPtr;
        dp.clear();
        for (const auto& b : src.pending) {
            auto& rmap = dp[b.value];
            for (const auto& r : b.ranges) rmap.emplace_hint(rmap.end(), r.lo, r.hi);
        }
        dst.*PendingRangesPtr = src.pending_ranges;
        dst.*OverflowFirstPtr = src.overflow_first;
        dst.*OverflowLastPtr = src.overflow_last;
        dst.*FinishedFloorPtr = src.finished_floor;
        dst.*CompletedPtr = src.completed;
        dst.*SequencePtr = src.sequence;

        auto& df = dst.*FinishedPtr;
        df.clear();
        using SpanT = typename std::remove_reference_t<decltype(df)>::mapped_type;
        for (const auto& lf : src.leaves)
            for (uint16_t j = 0; j < lf.count; ++j)
                df.emplace_hint(df.end(), lf.items[j].lo, SpanT{lf.items[j].end, lf.items[j].value});

        auto& dimgs = dst.*ImagesPtr;
        for (std::size_t i = 0; i < 4; ++i) {
            dimgs[i].ranges.clear();
            dimgs[i].longest = src.images[i].longest;
            using ImageT = typename std::remove_reference_t<decltype(dimgs[i].ranges)>::mapped_type;
            for (const auto& e : src.images[i].ranges)
                dimgs[i].ranges.emplace_hint(dimgs[i].ranges.end(),
                                             std::pair<uint64_t, uint32_t>{e.lo, e.id},
                                             ImageT{e.end, e.first_write, e.draw, e.write});
        }
    }
};

template struct LegacyBridgeImpl<
    &GpuWriteHistory::pending,
    &GpuWriteHistory::finished,
    &GpuWriteHistory::pending_ranges,
    &GpuWriteHistory::overflow_first,
    &GpuWriteHistory::overflow_last,
    &GpuWriteHistory::finished_floor,
    &GpuWriteHistory::completed,
    &GpuWriteHistory::images,
    &GpuWriteHistory::sequence>;
}  // namespace detail

class GpuOwnedBTree {
public:
    static constexpr std::size_t max_entries = 65536;
    static constexpr std::size_t kLeafCap = 128;
    static constexpr std::size_t kLeafHalf = 64;

    struct Entry {
        uint64_t lo = 0;
        uint64_t hi = 0;
        uint64_t gen = 0;
    };
    struct OwnedLeaf {
        uint64_t min_lo = 0;
        uint16_t count = 0;
        Entry items[kLeafCap]{};
    };
    struct MruSlot {
        uint64_t lo = 0;
        uint64_t hi = 0;
        uint64_t struct_gen = 0;
        uint32_t leaf_idx = 0;
        uint16_t item_idx = 0;
    };

private:
    std::vector<OwnedLeaf> leaves;
    std::size_t total_entries = 0;
    std::array<MruSlot, 4> mru{};
    uint64_t struct_gen = 1;

    void bump_gen() {
        ++struct_gen;
        if (struct_gen == 0) struct_gen = 1;
    }

    void record_mru(uint64_t lo, uint64_t hi, std::size_t li, uint16_t idx) {
        const MruSlot slot{lo, hi, struct_gen, static_cast<uint32_t>(li), idx};
        for (std::size_t i = 0; i < 4; ++i) {
            if (mru[i].struct_gen == struct_gen && mru[i].lo == lo && mru[i].hi == hi) {
                mru[i] = slot;
                if (i != 0) std::swap(mru[0], mru[i]);
                return;
            }
        }
        mru[3] = mru[2];
        mru[2] = mru[1];
        mru[1] = mru[0];
        mru[0] = slot;
    }

    void insert_in_leaf(std::size_t li, uint16_t pos, const Entry& e) {
        OwnedLeaf& lf = leaves[li];
        if (pos < lf.count)
            std::memmove(lf.items + pos + 1, lf.items + pos, (lf.count - pos) * sizeof(Entry));
        lf.items[pos] = e;
        ++lf.count;
        lf.min_lo = lf.items[0].lo;
        ++total_entries;
        bump_gen();
        std::size_t rec_li = li;
        uint16_t rec_idx = pos;
        if (lf.count == kLeafCap) {
            OwnedLeaf right;
            right.count = static_cast<uint16_t>(kLeafHalf);
            std::memcpy(right.items, lf.items + kLeafHalf, kLeafHalf * sizeof(Entry));
            right.min_lo = right.items[0].lo;
            lf.count = static_cast<uint16_t>(kLeafHalf);
            leaves.insert(leaves.begin() + static_cast<std::ptrdiff_t>(li + 1), right);
            if (pos >= kLeafHalf) {
                rec_li = li + 1;
                rec_idx = static_cast<uint16_t>(pos - kLeafHalf);
            }
        }
        if (total_entries <= max_entries) record_mru(e.lo, e.hi, rec_li, rec_idx);
    }

    void erase_after_contained(std::size_t start_li, uint16_t start_idx, uint64_t hi) {
        // Erase all entries from (start_li, start_idx) onward with item.lo < hi && item.hi <= hi.
        for (std::size_t li = start_li; li < leaves.size();) {
            OwnedLeaf& lf = leaves[li];
            if (lf.min_lo >= hi) break;
            const uint16_t begin_j = (li == start_li) ? start_idx : 0;
            uint16_t write_j = begin_j;
            bool stopped = false;
            uint16_t j = begin_j;
            for (; j < lf.count; ++j) {
                if (lf.items[j].lo >= hi) {
                    stopped = true;
                    break;
                }
                if (lf.items[j].hi > hi) lf.items[write_j++] = lf.items[j];
            }
            const uint16_t erased = j - write_j;
            if (erased > 0) {
                total_entries -= erased;
                bump_gen();
                const uint16_t tail = static_cast<uint16_t>(lf.count - j);
                if (write_j == 0 && tail == 0) {
                    leaves.erase(leaves.begin() + static_cast<std::ptrdiff_t>(li));
                    if (stopped) break;
                    continue;
                }
                if (tail > 0 && write_j != j)
                    std::memmove(lf.items + write_j, lf.items + j, tail * sizeof(Entry));
                lf.count = static_cast<uint16_t>(write_j + tail);
                lf.min_lo = lf.items[0].lo;
            }
            if (stopped) break;
            ++li;
        }
    }

public:
    void insert(uint64_t lo, uint64_t hi, uint64_t gen) {
        if (lo >= hi) return;
        for (std::size_t i = 0; i < 4; ++i) {
            auto& m = mru[i];
            if (m.struct_gen == struct_gen && m.lo == lo && m.hi == hi) {
                leaves[m.leaf_idx].items[m.item_idx].gen = gen;
                if (i != 0) std::swap(mru[0], mru[i]);
                return;
            }
        }

        if (leaves.empty()) {
            OwnedLeaf lf;
            lf.min_lo = lo;
            lf.count = 1;
            lf.items[0] = Entry{lo, hi, gen};
            leaves.push_back(lf);
            total_entries = 1;
            bump_gen();
            record_mru(lo, hi, 0, 0);
            return;
        }

        auto lit = std::upper_bound(leaves.begin(), leaves.end(), lo,
                                    [](uint64_t v, const OwnedLeaf& lf) { return v < lf.min_lo; });
        std::size_t li = 0;
        uint16_t idx = 0;
        if (lit != leaves.begin()) {
            li = static_cast<std::size_t>(lit - leaves.begin() - 1);
            const OwnedLeaf& lf0 = leaves[li];
            auto iit = std::lower_bound(lf0.items, lf0.items + lf0.count, lo,
                                        [](const Entry& e, uint64_t v) { return e.lo < v; });
            idx = static_cast<uint16_t>(iit - lf0.items);
            if (idx == lf0.count && li + 1 < leaves.size()) {
                ++li;
                idx = 0;
            }
        }

        if (li < leaves.size() && idx < leaves[li].count && leaves[li].items[idx].lo == lo) {
            Entry& cur = leaves[li].items[idx];
            const bool same_hi = (cur.hi == hi);
            cur.hi = hi;
            cur.gen = gen;
            if (!same_hi) bump_gen();
            const std::size_t next_li = (idx + 1 < leaves[li].count) ? li : li + 1;
            const uint16_t next_idx = (idx + 1 < leaves[li].count) ? static_cast<uint16_t>(idx + 1) : 0;
            erase_after_contained(next_li, next_idx, hi);
            record_mru(lo, hi, li, idx);
            return;
        }

        if (li < leaves.size() && idx < leaves[li].count)
            erase_after_contained(li, idx, hi);

        if (li < leaves.size()) {
            insert_in_leaf(li, idx, Entry{lo, hi, gen});
        } else if (leaves.empty()) {
            OwnedLeaf lf;
            lf.min_lo = lo;
            lf.count = 1;
            lf.items[0] = Entry{lo, hi, gen};
            leaves.push_back(lf);
            total_entries = 1;
            bump_gen();
            record_mru(lo, hi, 0, 0);
        } else {
            insert_in_leaf(leaves.size() - 1, leaves.back().count, Entry{lo, hi, gen});
        }

        while (total_entries > max_entries) {
            OwnedLeaf& front = leaves.front();
            --total_entries;
            bump_gen();
            if (front.count == 1) {
                leaves.erase(leaves.begin());
            } else {
                std::memmove(front.items, front.items + 1, (front.count - 1) * sizeof(Entry));
                --front.count;
                front.min_lo = front.items[0].lo;
            }
        }
    }

    bool has_exact(uint64_t lo, uint64_t hi) const {
        for (std::size_t i = 0; i < 4; ++i) {
            const auto& m = mru[i];
            if (m.struct_gen == struct_gen && m.lo == lo && m.hi == hi) return true;
        }
        if (leaves.empty()) return false;
        auto lit = std::upper_bound(leaves.begin(), leaves.end(), lo,
                                    [](uint64_t v, const OwnedLeaf& lf) { return v < lf.min_lo; });
        if (lit == leaves.begin()) return false;
        const OwnedLeaf& lf = leaves[static_cast<std::size_t>(lit - leaves.begin() - 1)];
        auto iit = std::lower_bound(lf.items, lf.items + lf.count, lo,
                                    [](const Entry& e, uint64_t v) { return e.lo < v; });
        return iit != lf.items + lf.count && iit->lo == lo && iit->hi == hi;
    }

    uint64_t owned_since(uint64_t gpu, uint64_t n) const {
        if (n == 0 || leaves.empty()) return 0;
        const uint64_t end = gpu + n;
        uint64_t covered = 0;
        uint64_t reach = gpu;
        uint64_t since = UINT64_MAX;

        auto lit = std::upper_bound(leaves.begin(), leaves.end(), gpu,
                                    [](uint64_t v, const OwnedLeaf& lf) { return v < lf.min_lo; });
        std::size_t li = lit == leaves.begin() ? 0 : static_cast<std::size_t>(lit - leaves.begin() - 1);
        const OwnedLeaf& lf0 = leaves[li];
        auto iit = std::upper_bound(lf0.items, lf0.items + lf0.count, gpu,
                                    [](uint64_t v, const Entry& e) { return v < e.lo; });
        uint16_t idx = static_cast<uint16_t>(iit - lf0.items);
        if (idx > 0) {
            --idx;
        } else if (li > 0) {
            --li;
            idx = static_cast<uint16_t>(leaves[li].count - 1);
        }

        for (; li < leaves.size(); ++li, idx = 0) {
            const OwnedLeaf& lf = leaves[li];
            if (lf.min_lo >= end) break;
            for (uint16_t j = idx; j < lf.count; ++j) {
                const Entry& e = lf.items[j];
                if (e.lo >= end) goto done;
                const uint64_t a = std::max(e.lo, gpu);
                const uint64_t b = std::min(e.hi, end);
                if (b <= a) continue;
                since = std::min<uint64_t>(since, e.gen);
                const uint64_t start = std::max(a, reach);
                if (b > start) {
                    covered += b - start;
                    reach = b;
                }
            }
        }
    done:
        return covered >= n && since != UINT64_MAX ? std::max<uint64_t>(since, 1) : 0;
    }

    void erase_contained(uint64_t lo, uint64_t hi) {
        if (lo >= hi || leaves.empty()) return;
        auto lit = std::upper_bound(leaves.begin(), leaves.end(), lo,
                                    [](uint64_t v, const OwnedLeaf& lf) { return v < lf.min_lo; });
        std::size_t li = 0;
        uint16_t idx = 0;
        if (lit != leaves.begin()) {
            li = static_cast<std::size_t>(lit - leaves.begin() - 1);
            const OwnedLeaf& lf0 = leaves[li];
            auto iit = std::lower_bound(lf0.items, lf0.items + lf0.count, lo,
                                        [](const Entry& e, uint64_t v) { return e.lo < v; });
            idx = static_cast<uint16_t>(iit - lf0.items);
            if (idx == lf0.count && li + 1 < leaves.size()) {
                ++li;
                idx = 0;
            }
        }
        if (li < leaves.size() && idx < leaves[li].count)
            erase_after_contained(li, idx, hi);
    }

    template <typename GenT>
    void sync_from(const std::map<uint64_t, std::pair<uint64_t, GenT>>& src) {
        leaves.clear();
        mru = {};
        bump_gen();
        total_entries = src.size();
        if (src.empty()) return;
        OwnedLeaf cur{};
        for (const auto& [lo, val] : src) {
            if (cur.count == kLeafHalf) {
                leaves.push_back(cur);
                cur = OwnedLeaf{};
            }
            if (cur.count == 0) cur.min_lo = lo;
            cur.items[cur.count++] = Entry{lo, val.first, static_cast<uint64_t>(val.second)};
        }
        if (cur.count > 0) leaves.push_back(cur);
    }

    template <typename GenT>
    void sync_to(std::map<uint64_t, std::pair<uint64_t, GenT>>& dst) const {
        dst.clear();
        for (const auto& lf : leaves)
            for (uint16_t j = 0; j < lf.count; ++j)
                dst.emplace_hint(dst.end(), lf.items[j].lo,
                                 std::pair<uint64_t, GenT>{lf.items[j].hi, static_cast<GenT>(lf.items[j].gen)});
    }

    std::size_t size() const { return total_entries; }
    std::size_t leaf_count() const { return leaves.size(); }
};

struct TexGetKey {
    uint64_t gpu;
    uint32_t width, height, depth, levels, stride;
    uint16_t format, target;
    uint8_t samples, tile_h, tile_d, is_linear;
};

inline bool operator==(const TexGetKey& a, const TexGetKey& b) {
    return a.gpu == b.gpu && a.width == b.width && a.height == b.height &&
           a.depth == b.depth && a.levels == b.levels && a.stride == b.stride &&
           a.format == b.format && a.target == b.target &&
           a.samples == b.samples && a.tile_h == b.tile_h &&
           a.tile_d == b.tile_d && a.is_linear == b.is_linear;
}

struct TexGetSlot {
    TexGetKey key;
    uint32_t _pad;
    Texture* tex;
    uint64_t destroy_gen;
};

struct TexGetMemo {
    static constexpr std::size_t kSets = 64;
    static constexpr std::size_t kWays = 2;
    TexGetSlot slots[kSets][kWays];
    uint64_t mru_bits;

    static inline std::size_t set_of(const TexGetKey& k) {
        uint64_t h = k.gpu ^ (k.gpu >> 17) ^ (k.gpu >> 33);
        h ^= uint64_t(k.width) * 0x9e3779b97f4a7c15ull;
        h ^= uint64_t(k.height) * 0xbf58476d1ce4e5b9ull;
        h ^= (uint64_t(k.format) << 16) | k.target;
        h ^= (uint64_t(k.levels) << 24) | (uint64_t(k.depth) << 8) | k.samples;
        h ^= h >> 30;
        return static_cast<std::size_t>(h) & (kSets - 1);
    }

    Texture* lookup(const TexGetKey& k, uint64_t cur_destroy_gen) {
        const std::size_t s = set_of(k);
        for (std::size_t w = 0; w < kWays; ++w) {
            const TexGetSlot& slot = slots[s][w];
            if (slot.tex && slot.destroy_gen == cur_destroy_gen && slot.key == k) {
                if (w == 0) mru_bits &= ~(1ull << s);
                else mru_bits |= (1ull << s);
                return slot.tex;
            }
        }
        return nullptr;
    }

    void store(const TexGetKey& k, Texture* tex, uint64_t cur_destroy_gen) {
        if (!tex) return;
        const std::size_t s = set_of(k);
        for (std::size_t w = 0; w < kWays; ++w) {
            if (slots[s][w].tex && slots[s][w].key == k) {
                slots[s][w].tex = tex;
                slots[s][w].destroy_gen = cur_destroy_gen;
                if (w == 0) mru_bits &= ~(1ull << s);
                else mru_bits |= (1ull << s);
                return;
            }
        }
        std::size_t victim = ((mru_bits >> s) & 1ull) ? 0 : 1;
        if (!slots[s][0].tex || slots[s][0].destroy_gen != cur_destroy_gen) victim = 0;
        else if (!slots[s][1].tex || slots[s][1].destroy_gen != cur_destroy_gen) victim = 1;
        slots[s][victim].key = k;
        slots[s][victim]._pad = 0;
        slots[s][victim].tex = tex;
        slots[s][victim].destroy_gen = cur_destroy_gen;
        if (victim == 0) mru_bits &= ~(1ull << s);
        else mru_bits |= (1ull << s);
    }

    void invalidate() {
        std::memset(this, 0, sizeof(*this));
    }
};

static_assert(std::is_trivial_v<TexGetMemo>, "TexGetMemo must be trivial");
static_assert(std::is_trivially_destructible_v<TexGetMemo>, "TexGetMemo must be trivially destructible");

}  // namespace mkwvk
