// src/kernels/cuda/route_prior.cu - STRATA_ROUTE_PRIOR=lambda: cache-conditioned routing (opt-in, changes the output).
//
// "Mixture of Cache-Conditional Experts" (arXiv 2412.00099), without training: when a token's 10 experts are picked,
// an expert already in VRAM gets a `lambda` bonus on its logit.  The SELECTION uses the biased logits; the WEIGHTS stay
// the router's (softmax over the 512 unbiased logits), renormalised over the 10 picked like the native router.  Fewer
// missed experts to copy over PCIe or compute on the CPU.  Unlike STRATA_ROUTE_RESIDENT (a missed tail expert swapped
// for the best resident one within a logit margin), every rank can move, by an amount the logits decide.
#include "strata/kernels/route_prior.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>

namespace strata::kernels {
namespace {

__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m, 32));
    return v;
}
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m, 32);
    return v;
}

// one warp per token; 512 experts = 16 values per lane (as the native router)
__global__ void route_prior_k(const float* __restrict__ logits, const int32_t* __restrict__ res, float lambda,
                                  int32_t* __restrict__ ids, float* __restrict__ weights) {
    const float* lg = logits + (size_t) blockIdx.x * 512;
    int32_t* id = ids + (size_t) blockIdx.x * 10;
    float* w = weights + (size_t) blockIdx.x * 10;
    const int lane = threadIdx.x;
    float p[16], s[16];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) { p[i] = lg[lane + 32 * i]; mx = fmaxf(mx, p[i]); }
    mx = wmax(mx);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int e = lane + 32 * i;
        s[i] = p[i] + (res[e] >= 0 ? lambda : 0.0f);      // the selection score
        p[i] = expf(p[i] - mx);                            // the router's probability (unnormalised)
        sum += p[i];
    }
    (void) wsum(sum);
    float sel_p = 0.0f, sel_sum = 0.0f;
    int sel_id = -1, sel_n = 0;
    for (int rank = 0; rank < 10; ++rank) {
        float best = -FLT_MAX, bp = 0.0f;
        int be = 1 << 30;
#pragma unroll
        for (int i = 0; i < 16; ++i)
            if (s[i] > best) { best = s[i]; be = lane + 32 * i; bp = p[i]; }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, m, 32);
            const int oe = __shfl_xor_sync(0xffffffffu, be, m, 32);
            const float op = __shfl_xor_sync(0xffffffffu, bp, m, 32);
            if (ob > best || (ob == best && oe < be)) { best = ob; be = oe; bp = op; }
        }
        // a fully degenerate token row (every s NaN or -inf: garbage logits) leaves be at the sentinel on every
        // lane: be >> 5 would index far past s[16], and writing the sentinel into ids kills the request on the
        // host's range check.
        if (be < 512 && (be & 31) == lane) s[be >> 5] = -FLT_MAX;
        if (lane == rank) { sel_id = be; sel_p = bp; }
        sel_sum += bp;                                      // the same on every lane
        sel_n += (be < 512);
    }
    // Commit ids and weights together, only when every rank found a real candidate and the picked mass is
    // finite-positive.  Otherwise - a fully degenerate row, or a partially degenerate one where the prior can
    // rank only k < 10 entries - the whole row keeps the router's own top-10 and its weights: a token the prior
    // cannot rank in full is unrouted by it, which is exactly what "prior not applied" means.  Committing a
    // partial selection per rank instead would mix prior ids and router ids in one row (possibly duplicating an
    // expert) while the weights were renormalised over the picked subset only - trailing native picks would keep
    // their ids but lose their weight to 0, and a single surviving score would take weight 1.0.
    if (lane < 10 && sel_n == 10 && isfinite(sel_sum) && sel_sum > 0.0f) {
        id[lane] = sel_id;
        w[lane] = sel_p / sel_sum;
    }
}

}  // namespace

void route_prior_top10(const float* logits, const int32_t* res_layer, float lambda, int32_t* ids, float* weights,
                             int n_tok, void* stream) {
    if (n_tok <= 0) return;
    route_prior_k<<<n_tok, 32, 0, (cudaStream_t) stream>>>(logits, res_layer, lambda, ids, weights);
}

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
namespace {
// Generic router's documented capacity is 64 selected experts, not model geometry.
__device__ bool p2_better(const float* z, int a, int b) {
    return z[a] > z[b] || (z[a] == z[b] && a < b);
}
__global__ void gated_prior_k(const float* logits, const int32_t* res, int32_t* ids, float* weights,
                              int ne, int k, core::p2::PriorParams cfg, core::p2::PriorRow* stats) {
    const int lane = threadIdx.x;
    const int t = blockIdx.x;
    const float* z = logits + (size_t)t * ne;
    int32_t* id = ids + (size_t)t * k;
    float* w = weights + (size_t)t * k;
    __shared__ int selected[64];
    __shared__ int valid;
    __shared__ double original_mass, original_weight;
    core::p2::PriorRow s{};
    if (lane == 0) {
        valid = 1; original_mass = 0; original_weight = 0;
        for (int j = 0; j < k; ++j) {
            const int e = id[j];
            if (e < 0 || e >= ne || !isfinite(w[j]) || w[j] <= 0) { valid = 0; break; }
            if (j && !p2_better(z, id[j-1], e)) { valid = 0; break; }
            selected[j] = e;
        }
        if (valid) for (int j = 0; j < k; ++j) {
            original_mass += exp(double(z[id[j]]) - double(z[id[0]]));
            original_weight += w[j];
            s.hits_before += res[id[j]] >= 0;
        }
        s.hits_after = s.hits_before;
    }
    __syncwarp();
    // Verify that the baseline's rounded-probability ordering also agrees with
    // raw-logit rank, including the cutoff. Malformed/ambiguous rows stay intact.
    bool finite = true;
    int outranks = 0;
    if (valid) for (int e = lane; e < ne; e += 32) {
        finite = finite && isfinite(z[e]);
        outranks += p2_better(z, e, id[k-1]);
    }
    const bool all_finite = __all_sync(0xffffffffu, finite);
    for (int off = 16; off; off >>= 1) outranks += __shfl_down_sync(0xffffffffu, outranks, off);
    if (lane == 0) valid = valid && all_finite && outranks == k-1 && isfinite(original_mass) && original_mass > 0;
    __syncwarp();
    if (!valid) {
        if (lane == 0) { stats[t] = core::p2::PriorRow{}; __threadfence_system(); }
        return;
    }
    if (lane == 0) s.rows = k;
    // Enumerate the original outside ranks, not a resident-only ranking.
    int prev = id[k-1];
    double removed = 0;
    for (int rank = 0; rank < cfg.window; ++rank) {
        int candidate = ne;
        float best = -INFINITY;
        for (int e = lane; e < ne; e += 32) {
            if (!p2_better(z, prev, e)) continue;
            const float v = z[e];
            if (v > best || (v == best && e < candidate)) { best = v; candidate = e; }
        }
        for (int off = 16; off; off >>= 1) {
            const float v = __shfl_down_sync(0xffffffffu, best, off);
            const int e = __shfl_down_sync(0xffffffffu, candidate, off);
            if (v > best || (v == best && e < candidate)) { best = v; candidate = e; }
        }
        candidate = __shfl_sync(0xffffffffu, candidate, 0);
        if (candidate == ne) break;
        prev = candidate;
        int stop = 0;
        if (lane == 0 && res[candidate] >= 0) {
            int j = k-1;
            while (j >= cfg.protect && res[selected[j]] >= 0) --j;
            if (j < cfg.protect) {
                for (int a = 0; a < cfg.protect; ++a) s.anchor_blocked += res[selected[a]] < 0;
                stop = 1;
            } else {
                const int cold = selected[j];
                const double gap = double(z[cold]) - double(z[candidate]);
                const double mass = exp(double(z[cold]) - double(z[id[0]])) / original_mass;
                if (gap > cfg.margin) ++s.margin_blocked;
                else if (removed + mass > cfg.removed_max) ++s.budget_blocked;
                else if (exp(double(z[candidate]) - double(z[id[0]])) > 0) {
                    selected[j] = candidate; removed += mass;
                    ++s.swaps; ++s.hits_after; s.gap_sum += gap;
                    stop = s.swaps >= cfg.swaps;
                }
            }
        }
        if (__shfl_sync(0xffffffffu, stop, 0)) break;
    }
    if (lane == 0) {
        if (s.swaps) {
            // Original anchors cannot move; restore unbiased descending rank.
            for (int j = 1; j < k; ++j) {
                const int e = selected[j]; int a = j;
                while (a && p2_better(z, e, selected[a-1])) { selected[a] = selected[a-1]; --a; }
                selected[a] = e;
            }
            const double mx = z[selected[0]];
            double sum = 0;
            for (int j = 0; j < k; ++j) sum += exp(double(z[selected[j]]) - mx);
            for (int j = 0; j < k; ++j) {
                id[j] = selected[j];
                w[j] = float(original_weight * exp(double(z[selected[j]]) - mx) / sum);
            }
        }
        stats[t] = s;
        __threadfence_system(); // same writer publishes statistics before the later doorbell
    }
}
__global__ void return_weights_k(float* w, const volatile float* mapped_w, int entries) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < entries) w[i] = mapped_w[i];
}
} // namespace
void route_gated_prior(const float* logits, const int32_t* res_layer, int32_t* ids, float* weights,
                       int n_tok, int ne, int k, core::p2::PriorParams params,
                       core::p2::PriorRow* stats, void* stream) {
    if (n_tok <= 0 || k < 1 || k > 64 || k >= ne || !stats) return;
    gated_prior_k<<<n_tok, 32, 0, (cudaStream_t)stream>>>(logits, res_layer, ids, weights, ne, k, params, stats);
}
void route_return_weights(float* weights, const float* mapped_weights, int entries, void* stream) {
    if (entries > 0) return_weights_k<<<(entries + 127) / 128, 128, 0, (cudaStream_t)stream>>>(weights, mapped_weights, entries);
}
#endif

}  // namespace strata::kernels
