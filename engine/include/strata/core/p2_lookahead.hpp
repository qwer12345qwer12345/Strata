#pragma once
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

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
// Single owner (the graph's host dispatcher). Only request_reset may be called from another thread.
// A new doorbell or completed window certifies that strictly earlier graph reads have finished.
// query(i) must report an actually completed transfer; an unrecorded event is never queried.
template<int N> class LookaheadSlots {
    enum class State { Free, Copy, Claimed, Quarantine };
    struct Slot { LookaheadKey key{}; State state = State::Free; bool stale = false; };
    std::array<Slot, N> slots_{};
    std::atomic<bool> reset_{false};
    void observe_reset() noexcept {
        if (reset_.exchange(false, std::memory_order_acq_rel))
            for (auto& s : slots_) s.stale = true;
    }
public:
    void request_reset() noexcept { reset_.store(true, std::memory_order_release); }
    template<class Query> void advance(std::uint64_t epoch, std::int64_t step, Query query) {
        observe_reset();
        for (int i = 0; i < N; ++i) {
            auto& s = slots_[i];
            const bool past = s.key.epoch < epoch || (s.key.epoch == epoch && s.key.step < step);
            if (s.state == State::Claimed && past) s = {};
            else if (s.state == State::Copy && (past || s.stale) && query(i)) s = {};
        }
    }
    int reserve(const LookaheadKey& k) noexcept {
        observe_reset();
        for (const auto& s : slots_) if (s.state != State::Free && s.key == k) return -1;
        for (int i = 0; i < N; ++i) if (slots_[i].state == State::Free) {
            slots_[i] = {k, State::Copy, false}; return i;
        }
        return -1;
    }
    void quarantine(int i) noexcept { slots_[i].state = State::Quarantine; }
    template<class Query> int take(const LookaheadKey& k, Query query) {
        observe_reset();
        for (int i = 0; i < N; ++i) {
            auto& s = slots_[i];
            if (s.state == State::Copy && !s.stale && s.key == k && query(i)) {
                s.state = State::Claimed; return i;
            }
        }
        return -1;
    }
};
// Exactly one invocation at park entry. No hints after a new job is observed.
template<class Idle, class Hint> void bounded_spin_prefetch(std::size_t lines, Idle idle, Hint hint) {
    for (std::size_t i = 0; i < lines && idle(); ++i) hint(i * 64);
}
} // namespace strata::core
