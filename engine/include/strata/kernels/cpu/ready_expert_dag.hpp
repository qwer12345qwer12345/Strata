#pragma once
#include "strata/platform/cpu_relax.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <stdexcept>

namespace strata::kernels::cpu {
// Epoch-local intrusive stacks: every tile has a unique, preallocated slot.
// A slot is published once and never recycled within an epoch (no ABA on a
// removed node). A producer publishes an entire Down chain in one CAS.
class ReadyExpertDag {
public:
    enum class Kind { Gu, Quant, Down };
    struct Task { Kind kind; int expert; int part; };
    static constexpr int max_experts = 96, max_groups = 4;
    // Two phases of <=4096 requested tiles, plus optional Quant and a per-expert early/tail Down plan.
    static constexpr int capacity = 2 * 4096 + 3 * max_experts;
    ReadyExpertDag() : nodes_(new Node[capacity]) {}
    // Called only by the host between epochs, after all participants returned.
    void reset(int experts, int gu, int down, int groups,
               std::chrono::microseconds spin = std::chrono::milliseconds(20), bool fused_quant = false,
               int down_tail = 0, int tail_experts = 0, int down_mid = 0, int mid_experts = 0) {
        const int quant_tasks = fused_quant ? 0 : 1;
        if (down_tail <= 0) down_tail = down;
        if (down_mid <= 0) down_mid = down;
        if (tail_experts < 0 || mid_experts < 0 || tail_experts + mid_experts > experts ||
            experts < 0 || experts > max_experts || gu <= 0 || down <= 0 || down_tail <= 0 || down_mid <= 0 ||
            groups < 1 || groups > max_groups)
            throw std::length_error("ready DAG invalid geometry");
        const int max_down = (std::max)(down, (std::max)(down_mid, down_tail));
        const int64_t slots = int64_t(experts) * (int64_t(gu) + quant_tasks + max_down);
        const int tail_count = (std::min)(experts, tail_experts);
        const int mid_count = (std::min)(experts - tail_count, mid_experts);
        const int64_t tasks = int64_t(experts) * (int64_t(gu) + quant_tasks) +
                              int64_t(experts - tail_count - mid_count) * down +
                              int64_t(mid_count) * down_mid + int64_t(tail_count) * down_tail;
        if (slots > capacity) throw std::length_error("ready DAG capacity exceeded");
        groups_ = groups; gu_ = gu; down_ = down; down_mid_ = down_mid; down_tail_ = down_tail; max_down_ = max_down;
        tail_experts_ = tail_count; mid_experts_ = mid_count; fused_quant_ = fused_quant;
        stride_ = gu + quant_tasks + max_down;
        spin_ = spin;
        gu_experts_left_.store(experts, std::memory_order_relaxed);
        for (auto& q : queues_) q.head.store(-1, std::memory_order_relaxed);
        for (int e = 0; e < experts; ++e) down_parts_[(size_t)e].parts = 0;
        for (int e = experts - 1; e >= 0; --e) {
            left_[e].count.store(gu, std::memory_order_relaxed);
            const int base = e * stride_;
            for (int p = 0; p < gu; ++p) nodes_[base+p].task = {Kind::Gu,e,p};
            if (!fused_quant) nodes_[base+gu].task = {Kind::Quant,e,0};
            const int down_base = base + gu + quant_tasks;
            for (int p = 0; p < max_down_; ++p) nodes_[down_base+p].task = {Kind::Down,e,p};
            auto& head = queues_[e % groups_].head;
            for (int p = 0; p+1 < gu; ++p) nodes_[base+p].next = base+p+1;
            nodes_[base+gu-1].next = head.load(std::memory_order_relaxed);
            head.store(base, std::memory_order_relaxed);
        }
        remaining_.store((int) tasks, std::memory_order_relaxed);
    }

    // Extra tail resolution is bounded by the existing per-phase capacity, never by worker affinity.
    static int guided_parts(int units, int requested, int experts, int factor = 2) noexcept {
        if (units <= 0 || requested <= 0 || experts <= 0) return 0;
        const int cap = 4096 / experts;
        const int expanded = requested > cap / factor ? cap : requested * factor;
        return units < expanded ? units : expanded;
    }
    static int guided_parts_ratio(int units, int requested, int experts, int numerator, int denominator) noexcept {
        if (units <= 0 || requested <= 0 || experts <= 0 || numerator <= 0 || denominator <= 0) return 0;
        const int cap = 4096 / experts;
        const int64_t scaled = (int64_t(requested) * numerator + denominator - 1) / denominator;
        return (int) (std::min<int64_t>)(units, (std::min<int64_t>)(cap, scaled));
    }
    /// Chosen when the expert's final Gu tile publishes its Down work. A consumer
    /// calls this only after acquiring the queue publication for that Down task.
    int down_parts(int expert) const noexcept { return down_parts_[(size_t)expert].parts; }
    // Build front-large / tail-small ranges once on the host. Every part is non-empty,
    // ranges are contiguous, and their sizes are monotonically non-increasing.
    static bool build_guided_bounds(int rows, int parts, int* bounds) noexcept {
        if (bounds == nullptr || rows <= 0 || parts <= 0 || rows < parts) return false;
        bounds[0] = 0;
        int remaining = rows;
        int64_t remaining_weight = int64_t(parts) * (parts + 1) / 2;
        for (int p = 0; p < parts; ++p) {
            const int weight = parts - p;
            const int extra = remaining - weight;
            const int allocated = (int) ((int64_t(extra) * weight + remaining_weight - 1) / remaining_weight);
            const int chunk = 1 + allocated;
            bounds[p + 1] = bounds[p] + chunk;
            remaining -= chunk;
            remaining_weight -= weight;
        }
        return bounds[parts] == rows;
    }
    bool take(int home, Task& task) {
        using Clock = std::chrono::steady_clock;
        if (try_take(home, task)) return true;
        if (!remaining_.load(std::memory_order_acquire)) return false;
        const auto until = Clock::now() + spin_;
        unsigned spins = 0;
        for (;;) {
            if (spin_.count() > 0 && (++spins & 31u) != 0) {
                strata_cpu_pause();
                if (try_take(home, task)) return true;
                if (!remaining_.load(std::memory_order_acquire)) return false;
                continue;
            }
            if (spin_.count() > 0 && Clock::now() < until) continue;
            // Snapshot BEFORE rechecking work/completion. A release publication
            // racing this scan either becomes visible or changes the sequence;
            // atomic::wait cannot sleep through that change.
            const auto seq = event_.load(std::memory_order_acquire);
            if (try_take(home, task)) return true;
            if (!remaining_.load(std::memory_order_acquire)) return false;
            event_.wait(seq, std::memory_order_acquire);
        }
    }
    void finish(Task task) {
        const int base = task.expert * stride_;
        bool published = false;
        // acq_rel RMW chain joins ALL GU producers, not just the last writer.
        if (task.kind == Kind::Gu && left_[task.expert].count.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            const int rem = gu_experts_left_.fetch_sub(1, std::memory_order_acq_rel);
            const int parts = rem <= tail_experts_ ? down_tail_
                              : (rem <= tail_experts_ + mid_experts_ ? down_mid_ : down_);
            down_parts_[(size_t)task.expert].parts = parts;
            if (fused_quant_) publish_down(base, parts);
            else push(task.expert % groups_, base+gu_, base+gu_);
            published = true;
        } else if (task.kind == Kind::Quant) {
            publish_down(base, down_parts_[(size_t)task.expert].parts);
            published = true;
        }
        const bool done = remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1;
        if (published || done) {
            event_.fetch_add(1, std::memory_order_release);
            event_.notify_all(); // libstdc++ avoids futex wake when no waiter exists
        }
    }
private:
    struct Node { Task task; int next; };
    struct alignas(64) Queue { std::atomic<int> head{-1}; };
    struct alignas(64) Counter { std::atomic<int> count{0}; };
    static_assert(std::atomic<int>::is_always_lock_free && std::atomic<uint32_t>::is_always_lock_free);
    void publish_down(int base, int parts) {
        const int first = base + gu_ + (fused_quant_ ? 0 : 1);
        const int last = first + parts - 1;
        for (int i = first; i < last; ++i) nodes_[i].next = i + 1;
        push((base / stride_) % groups_, first, last);
    }
    void push(int group, int first, int last) {
        auto& head = queues_[group].head;
        int old = head.load(std::memory_order_acquire);
        do { nodes_[last].next = old; }
        while (!head.compare_exchange_weak(old, first, std::memory_order_acq_rel, std::memory_order_acquire));
    }
    bool try_take(int home, Task& task) {
        const int left = remaining_.load(std::memory_order_acquire);
        if (!left || (home > 0 && left <= 8)) return false; // P-group tail preference
        for (int offset = 0; offset < groups_; ++offset) {
            auto& head = queues_[(home + offset) % groups_].head;
            int old = head.load(std::memory_order_acquire);
            while (old >= 0) {
                const int next = nodes_[old].next; // immutable after publication
                if (head.compare_exchange_weak(old, next, std::memory_order_acq_rel, std::memory_order_acquire)) {
                    task = nodes_[old].task;
                    return true;
                }
            }
        }
        return false;
    }
    std::unique_ptr<Node[]> nodes_;
    std::array<Queue,max_groups> queues_;
    std::array<Counter,max_experts> left_;
    struct alignas(64) DownPlan { int parts = 0; };
    std::array<DownPlan,max_experts> down_parts_;
    alignas(64) std::atomic<int> gu_experts_left_{0};
    alignas(64) std::atomic<int> remaining_{0};
    alignas(64) std::atomic<uint32_t> event_{0};
    int groups_ = 1, gu_ = 0, down_ = 0, down_mid_ = 0, down_tail_ = 0, max_down_ = 0;
    int mid_experts_ = 0, tail_experts_ = 0, stride_ = 0;
    bool fused_quant_ = false;
    std::chrono::microseconds spin_{20000};
};
} // namespace strata::kernels::cpu
