#pragma once

#include "strata/kernels/cpu/tq_cpu.hpp"
#include "strata/platform/cpu_relax.hpp"
#include <atomic>
#include <thread>
#if defined(__linux__)
#include <sched.h>
#endif

namespace strata::kernels::cpu {

/// Each GU activation becomes read-only after cooperative chunk publication.
struct TqActCache {
    const void* source[kTqMaxTokens] = {};
    mutable tq_detail::TqAct items[kTqMaxTokens];
    // 16 Q8 blocks = 512 values = 16 complete int16 cache lines,
    // and one complete 64-byte scale line. Each writer owns disjoint cache lines.
    struct alignas(64) Work {
        std::atomic<int> next{0};
        std::atomic<int> completed{0};
    };
    mutable Work work[kTqMaxTokens];
    static constexpr int blocks_per_chunk = 16;
    int count = 0;
    int n = 0;
};

static_assert(alignof(tq_detail::TqAct) >= 64 && sizeof(tq_detail::TqAct) % 64 == 0);
static_assert(std::atomic<int>::is_always_lock_free);
/// Host prepares pointer identities only, before publishing the batch.
inline bool tq_act_cache_prepare(TqActCache& cache, const void* const* act, int count, int n) {
    cache.count = 0;
    cache.n = 0;
    if (act == nullptr || count <= 0 || n <= 0 || n > kTqMaxN || n % 32 != 0) return false;
    for (int i = 0; i < count; ++i) {
        if (act[i] == nullptr) { cache.count = 0; return false; }
        int found = -1;
        for (int j = 0; j < cache.count; ++j)
            if (cache.source[j] == act[i]) { found = j; break; }
        if (found >= 0) continue;
        if (cache.count == kTqMaxTokens) { cache.count = 0; return false; }
        const int slot = cache.count++;
        cache.source[slot] = act[i];
        cache.work[slot].next.store(0, std::memory_order_relaxed);
        cache.work[slot].completed.store(0, std::memory_order_relaxed);
    }
    cache.n = n;
    return cache.count > 0;
}

/// Every caller helps claim all remaining chunks before waiting. No worker can be trapped
/// behind a spinning cohort that owns the only uncompleted chunk: waiters yield the OS CPU.
template<class UnpackRange>
inline void tq_act_cache_ensure_token(const TqActCache& cache, int slot, UnpackRange&& unpack_range) {
    const int blocks = cache.n / 32;
    constexpr int step = TqActCache::blocks_per_chunk;
    const int chunks = (blocks + step - 1) / step;
    auto& w = cache.work[slot];
    if (w.completed.load(std::memory_order_acquire) == chunks) return;

    // fetch_add gives each 512-element chunk exactly one owner; every entrant drains
    // any work still unclaimed instead of passively waiting for another worker.
    int k = w.next.fetch_add(1, std::memory_order_relaxed);
    while (k < chunks) {
        const int first = k * step;
        const int last = first + step < blocks ? first + step : blocks;
        unpack_range(cache.source[slot], first, last, cache.items[slot]);
        // Release publishes this chunk. The final acquire load observes the release
        // sequence of all completion RMWs before any consumer reads TqAct.
        w.completed.fetch_add(1, std::memory_order_release);
        k = w.next.fetch_add(1, std::memory_order_relaxed);
    }

    unsigned pauses = 0;
    while (w.completed.load(std::memory_order_acquire) != chunks) {
        if (++pauses < 128) {
            strata_cpu_pause();
        } else {
#if defined(__linux__)
            (void) sched_yield();
#else
            std::this_thread::yield();
#endif
            pauses = 0;
        }
    }
}

/// Eager helper for tests and callers outside the pool.
bool tq_act_cache_build(TqActCache& cache, const void* const* act, int count, int n);

/// Use the shared cache without unpacking. False means a source was absent and the caller should use tq_gu_rows().
bool tq_gu_rows_cached(TqIsa isa, int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                       const void* const* act, int nt, const TqActCache& cache, float* const* ff, int r0, int r1);

} // namespace strata::kernels::cpu
