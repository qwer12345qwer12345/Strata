#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::core {
struct LookaheadKey {
    std::uint64_t epoch = 0;
    std::int64_t step = -1, layer = -1;
    int expert = -1;
    std::size_t bytes = 0;
    bool operator==(const LookaheadKey& b) const noexcept {
        return epoch == b.epoch && step == b.step && layer == b.layer && expert == b.expert && bytes == b.bytes;
    }
};
// Single dispatcher owns all state except reset_. Claimed means the graph may
// still read the slot, regardless of the H2D event or the next doorbell.
class LookaheadSlots {
    enum class State { Free, Copy, Expired, Claimed, Quarantine };
    struct Slot { LookaheadKey key{}; State state = State::Free; bool stale = false; };
    std::vector<Slot> slots_;
    std::atomic<bool> reset_{false};
    void observe_reset() noexcept {
        if (reset_.exchange(false, std::memory_order_acq_rel))
            for (auto& s : slots_) s.stale = true;
    }
public:
    explicit LookaheadSlots(std::size_t n = 0) : slots_(n) {}
    void configure(std::size_t n) { slots_.resize(n); } // initialization only
    void request_reset() noexcept { reset_.store(true, std::memory_order_release); }
    template<class Query, class Miss> void advance(std::uint64_t epoch, std::int64_t step, Query query, Miss miss) {
        observe_reset();
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            auto& s = slots_[i];
            const bool past = s.key.epoch < epoch || (s.key.epoch == epoch && s.key.step < step);
            if (s.state == State::Copy && (past || s.stale)) { s.state = State::Expired; miss(); }
            if (s.state == State::Expired && query(static_cast<int>(i))) s = {};
        }
    }
    // Call ONLY after successful completion of the real consumer graph.
    template<class Query, class Miss> void finish(std::uint64_t epoch, Query query, Miss miss) {
        for (auto& s : slots_)
            if (s.state == State::Claimed && s.key.epoch <= epoch) s = {};
        advance(epoch, INT64_MAX, query, miss);
    }
    int reserve(const LookaheadKey& k) noexcept {
        observe_reset();
        for (const auto& s : slots_) if (s.state != State::Free && s.key == k) return -1;
        for (std::size_t i = 0; i < slots_.size(); ++i) if (slots_[i].state == State::Free) {
            slots_[i] = {k, State::Copy, false}; return static_cast<int>(i);
        }
        return -1;
    }
    void quarantine(int i) noexcept { slots_[static_cast<std::size_t>(i)].state = State::Quarantine; }
    template<class Query> int pending(Query query) const {
        int n = 0;
        for (std::size_t i = 0; i < slots_.size(); ++i)
            if ((slots_[i].state == State::Copy || slots_[i].state == State::Expired) && !query(static_cast<int>(i))) ++n;
        return n;
    }
    template<class Query> int take(const LookaheadKey& k, Query query) {
        observe_reset();
        for (std::size_t i = 0; i < slots_.size(); ++i) {
            auto& s = slots_[i];
            if (s.state == State::Copy && !s.stale && s.key == k && query(static_cast<int>(i))) {
                s.state = State::Claimed; return static_cast<int>(i);
            }
        }
        return -1;
    }
};
class LookaheadHitGate {
    std::array<bool, 32> samples_{};
    unsigned pos_ = 0, size_ = 0, hits_ = 0, cooldown_ = 0;
    double threshold_ = 0.35;
    unsigned pause_steps_ = 64;
public:
    std::uint64_t issued = 0, hits = 0, misses = 0, pauses = 0, suppressed = 0, resident_skips = 0;
    void configure(double threshold, unsigned steps) noexcept { threshold_ = threshold; pause_steps_ = steps; }
    bool allow() const noexcept { return cooldown_ == 0; }
    void tick() noexcept { if (cooldown_) --cooldown_; }
    double rate() const noexcept { return hits + misses ? double(hits) / double(hits + misses) : 0.0; }
    void record(bool hit) noexcept {
        if (hit) ++hits; else ++misses;
        if (cooldown_) return;
        if (size_ == samples_.size()) hits_ -= samples_[pos_]; else ++size_;
        samples_[pos_] = hit; hits_ += hit;
        pos_ = (pos_ + 1) % samples_.size();
        if (size_ >= 16 && double(hits_) / size_ < threshold_) {
            ++pauses; cooldown_ = pause_steps_; pos_ = size_ = hits_ = 0;
        }
    }
};
inline bool lookahead_width(int t, int groups) noexcept { return t >= 1 && t <= 8 && groups == 1; }
inline bool lookahead_cold(const std::int32_t* row, int expert, std::int64_t count) noexcept {
    return row && expert >= 0 && expert < count && row[expert] < 0;
}
struct PrefetchShard { std::size_t first = 0, count = 0; };
// Partition physical cache lines, including an unaligned first/last line. The
// cap applies to each expert, not to the global partition before sharding.
inline PrefetchShard prefetch_shard(std::size_t bytes, std::size_t misalignment,
                                   std::size_t worker, std::size_t workers, std::size_t cap) noexcept {
    if (!bytes || !workers || worker >= workers) return {};
    const std::size_t lines = (bytes + misalignment + 63) / 64;
    const std::size_t first = lines * worker / workers, end = lines * (worker + 1) / workers;
    return {first, std::min(end - first, cap)};
}
inline std::size_t prefetch_offset(std::size_t line, std::size_t misalignment) noexcept {
    return line * 64 < misalignment ? 0 : line * 64 - misalignment;
}
inline PrefetchShard lut_prefetch_shard(bool enabled, bool first_step, std::size_t worker, std::size_t workers) noexcept {
    return enabled && first_step ? prefetch_shard(256 * 1024, 0, worker, workers, 4096) : PrefetchShard{};
}
template<class Idle, class Hint> void bounded_spin_prefetch(std::size_t lines, Idle idle, Hint hint) {
    for (std::size_t i = 0; i < lines && idle(); ++i) hint(i * 64);
}
} // namespace strata::core
