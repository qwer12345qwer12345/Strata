#pragma once

#include "strata/kernels/cpu/tq_cpu.hpp"
#include <atomic>

namespace strata::kernels::cpu {

/// Read-only after construction: unique layer input activations unpacked once for all CPU experts.
struct TqActCache {
    const void* source[kTqMaxTokens] = {};
    mutable tq_detail::TqAct items[kTqMaxTokens];
    // 16 Q8 blocks = 512 values = 16 complete scale cache lines' worth of values,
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
/// Host prepares metadata only, before publishing the batch. GU workers cooperatively fill on demand.
bool tq_act_cache_prepare(TqActCache& cache, const void* const* act, int count, int n);
/// Eager helper for tests and callers outside the pool.
bool tq_act_cache_build(TqActCache& cache, const void* const* act, int count, int n);

/// Use the shared cache without unpacking. False means a source was absent and the caller should use tq_gu_rows().
bool tq_gu_rows_cached(TqIsa isa, int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                       const void* const* act, int nt, const TqActCache& cache, float* const* ff, int r0, int r1);

} // namespace strata::kernels::cpu
