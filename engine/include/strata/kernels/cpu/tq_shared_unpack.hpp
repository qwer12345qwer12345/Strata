#pragma once

#include "strata/kernels/cpu/tq_cpu.hpp"

namespace strata::kernels::cpu {

/// Read-only after construction: unique layer input activations unpacked once for all CPU experts.
struct TqActCache {
    const void* source[kTqMaxTokens] = {};
    tq_detail::TqAct items[kTqMaxTokens];
    int count = 0;
    int n = 0;
};

/// Unpack each distinct Q8_0 source pointer once. Returns false if the set does not fit the fixed token cache.
bool tq_act_cache_build(TqActCache& cache, const void* const* act, int count, int n);

/// Use the shared cache without unpacking. False means a source was absent and the caller should use tq_gu_rows().
bool tq_gu_rows_cached(TqIsa isa, int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                       const void* const* act, int nt, const TqActCache& cache, float* const* ff, int r0, int r1);

} // namespace strata::kernels::cpu
