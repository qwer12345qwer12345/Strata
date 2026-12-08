// src/kernels/cpu/tq_avx2.cpp - the trellis expert rows (TQ2_T / TQK6 / TQK7) on AVX2 + FMA (tq_cpu.hpp).
// Compiled for AVX2 only and reached behind cpu_avx2_ok(), so nothing here can fault on an older CPU.
//
// Per 128-weight block: the 32 states in scalar code (tq_states.hpp: one 32-bit read, a shift and a mask each, used
// as table indices straight away), four 8-byte state-table rows per YMM register as scalar loads, then per token
// VPMADDWD against the unpacked int16 activations and a VPHADDD tree that leaves the four exact sub-block sums
// S[k] in one XMM, so the float part is the scalar kernel's, lane for lane.  The weights are decoded once per block
// for all the tokens of the group.
//
// Measured on Zen 5 (cycles per block, one token, AVX2): ~48 with this scheme; computing the states with byte
// shuffles instead (VPSHUFB / VPSRLVD per 8 states) and moving them to GPRs or through memory was slower (60-80),
// and ggml-cpu's AVX2 vec_dot for these types (agentionai llama.cpp, the same state table) takes about 2.3x as long.
#include "strata/kernels/cpu/tq_cpu.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include "tq_states.hpp"

#include <immintrin.h>

#include <cstdlib>

namespace strata::kernels::cpu::tq_detail {
namespace {

// four state-table rows (8 bytes each) into one YMM: a load and three broadcast loads blended in.  Broadcast loads
// and VPBLENDD avoid the shuffle port that VPINSRQ / VINSERTI128 need (the two measure the same on Zen 5).
inline __m256i rows4(const long long* tab, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3) {
    __m256i v = _mm256_castsi128_si256(_mm_loadl_epi64((const __m128i*) (tab + s0)));
    v = _mm256_blend_epi32(v, _mm256_set1_epi64x(tab[s1]), 0x0C);
    v = _mm256_blend_epi32(v, _mm256_set1_epi64x(tab[s2]), 0x30);
    return _mm256_blend_epi32(v, _mm256_set1_epi64x(tab[s3]), 0xC0);
}

namespace plain {
#define STRATA_TQ_ROW_VNNI 0
#define STRATA_TQ_ROW_FN
#include "tq_avx2_rows.inl"
}  // namespace plain

#if STRATA_AVXVNNI
namespace vnni {
#define STRATA_TQ_ROW_VNNI 1
#if defined(__GNUC__) || defined(__clang__)
#define STRATA_TQ_ROW_FN __attribute__((target("avxvnni")))
#else
#define STRATA_TQ_ROW_FN
#endif
#include "tq_avx2_rows.inl"
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include "tq_avx2_pair_v2.inl"
#include "tq_avx2_down_nb5.inl"
#endif
#define STRATA_PAIR_VNNI 1
#if defined(__GNUC__) || defined(__clang__)
#define STRATA_PAIR_FN __attribute__((target("avxvnni")))
#else
#define STRATA_PAIR_FN
#endif
#include "tq_avx2_pair.inl"
}  // namespace vnni

bool tq_vnni_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_TQ_AVXVNNI");
        return cpu_avxvnni_ok() && !(v && v[0] == '0');
    }();
    return on;
}

// Read once, both experimental paths are independently opt-in.
bool tq_vnni_wide_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_TQ_AVXVNNI_WIDE");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}
bool tq_vnni_pair_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_TQ_AVXVNNI_PAIR");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}
bool tq_vnni_narrow_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_TQ_AVXVNNI_NARROW");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}
#endif

// TQP (147-149): 64 pair-steps per 128-value block.  A step's two weights are the FIRST pair of its state
// table row, so 8 states make one YMM of 16 int16 weights, and a 32-value group (16 steps) is two YMM of
// weights against two YMM of activations: VPMADDWD, one exact int32 sum per group, then the four group sums
// go into the same per-token __m128 the other kernels use, so the float part is the scalar kernel's.
inline __m256i pairs8(const int16_t* tab, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3, uint32_t s4,
                      uint32_t s5, uint32_t s6, uint32_t s7) {
    const __m128i a0 = _mm_unpacklo_epi32(_mm_loadl_epi64((const __m128i*) (tab + 4 * s0)),
                                          _mm_loadl_epi64((const __m128i*) (tab + 4 * s1)));
    const __m128i a1 = _mm_unpacklo_epi32(_mm_loadl_epi64((const __m128i*) (tab + 4 * s2)),
                                          _mm_loadl_epi64((const __m128i*) (tab + 4 * s3)));
    const __m128i a2 = _mm_unpacklo_epi32(_mm_loadl_epi64((const __m128i*) (tab + 4 * s4)),
                                          _mm_loadl_epi64((const __m128i*) (tab + 4 * s5)));
    const __m128i a3 = _mm_unpacklo_epi32(_mm_loadl_epi64((const __m128i*) (tab + 4 * s6)),
                                          _mm_loadl_epi64((const __m128i*) (tab + 4 * s7)));
    return _mm256_set_m128i(_mm_unpacklo_epi64(a2, a3), _mm_unpacklo_epi64(a0, a1));
}

template <int KB>
void rows_tqp_t(const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt, float* const* out, int r0,
                int r1) {
    const int nb = n / 128;
    constexpr size_t bsz = 2 + 8 * KB;
    const int16_t* tab = tq_state_table();
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + (size_t) r * row_bytes;
        __m128 acc[kTqMaxTokens];
        for (int t = 0; t < nt; ++t) acc[t] = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = x + (size_t) i * bsz;
            uint32_t st[64];
            tq_states_tqp<KB>(blk + 2, st);
            __m256i wv[8];   // wv[2g], wv[2g+1]: the weights of the 32-value group g
#pragma GCC unroll 4
            for (int g = 0; g < 4; ++g) {
                const uint32_t* s = st + 16 * g;
                wv[2 * g] = pairs8(tab, s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]);
                wv[2 * g + 1] = pairs8(tab, s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15]);
            }
            const __m128 dx = _mm_set1_ps(tq_half_to_float(tq_ld16(blk)));
            for (int t = 0; t < nt; ++t) {
                const __m256i* q = (const __m256i*) (a[t]->q + 128 * i);
                int32_t sum[4];
#pragma GCC unroll 4
                for (int g = 0; g < 4; ++g) {
                    const __m256i p = _mm256_add_epi32(_mm256_madd_epi16(wv[2 * g], _mm256_load_si256(q + 2 * g)),
                                                       _mm256_madd_epi16(wv[2 * g + 1], _mm256_load_si256(q + 2 * g + 1)));
                    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
                    s = _mm_hadd_epi32(s, s);
                    s = _mm_hadd_epi32(s, s);
                    sum[g] = _mm_cvtsi128_si32(s);
                }
                const __m128 sc = _mm_mul_ps(dx, _mm_loadu_ps(a[t]->d + 4 * i));
                const __m128i s4 = _mm_set_epi32(sum[3], sum[2], sum[1], sum[0]);
                acc[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), sc, acc[t]);
            }
        }
        for (int t = 0; t < nt; ++t) {
            alignas(16) float v[4];
            _mm_store_ps(v, acc[t]);
            out[t][r] = ((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 8192.0f);
        }
    }
}

// The form of PR #5873 (STRATA_TQP_AVX2_FAST=1): the states from one 32-bit read each (tq_states_tqp_fast), the eight first-pairs of a
// vector loaded straight from the state table viewed as int32 (a row's first pair = its first int32), and one hadd tree for the four
// group sums, as rows_t.  Every value is the same exact int32 as above, so the output bytes are the same.
template <int KB>
void rows_tqp_fast_t(const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt, float* const* out, int r0,
                     int r1) {
    const int nb = n / 128;
    constexpr size_t bsz = 2 + 8 * KB;
    const int* tab32 = (const int*) tq_state_table();
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + (size_t) r * row_bytes;
        __m128 acc[kTqMaxTokens];
        for (int t = 0; t < nt; ++t) acc[t] = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = x + (size_t) i * bsz;
            uint32_t st[64];
            tq_states_tqp_fast<KB>(blk + 2, st);
            __m256i wv[8];   // wv[2g], wv[2g+1]: the weights of the 32-value group g
            for (int m = 0; m < 8; ++m) {
                const uint32_t* s = st + 8 * m;
                wv[m] = _mm256_setr_epi32(tab32[2 * s[0]], tab32[2 * s[1]], tab32[2 * s[2]], tab32[2 * s[3]],
                                          tab32[2 * s[4]], tab32[2 * s[5]], tab32[2 * s[6]], tab32[2 * s[7]]);
            }
            const __m128 dx = _mm_set1_ps(tq_half_to_float(tq_ld16(blk)));
            for (int t = 0; t < nt; ++t) {
                const __m256i* q = (const __m256i*) (a[t]->q + 128 * i);
                __m256i p[4];
                for (int g = 0; g < 4; ++g)
                    p[g] = _mm256_add_epi32(_mm256_madd_epi16(wv[2 * g], _mm256_load_si256(q + 2 * g)),
                                            _mm256_madd_epi16(wv[2 * g + 1], _mm256_load_si256(q + 2 * g + 1)));
                // one hadd tree for the four group sums (as rows_t): lane k = group k, exact int32
                const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(p[0], p[1]), _mm256_hadd_epi32(p[2], p[3]));
                const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
                const __m128 sc = _mm_mul_ps(dx, _mm_loadu_ps(a[t]->d + 4 * i));
                acc[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), sc, acc[t]);
            }
        }
        for (int t = 0; t < nt; ++t) {
            alignas(16) float v[4];
            _mm_store_ps(v, acc[t]);
            out[t][r] = ((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 8192.0f);
        }
    }
}

// #5873: off unless STRATA_TQP_AVX2_FAST=1 (read once).  Our paired A/B (GCC, Ryzen 5 5600X) did not reproduce the PR's gain.
bool tqp_fast_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_TQP_AVX2_FAST"); return v != nullptr && v[0] == '1'; }();
    return on;
}

}  // namespace

void tq_rows_avx2_tqp(int kb, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt,
                      float* const* out, int r0, int r1) {
    if (tqp_fast_on()) {
        if (kb == 5) rows_tqp_fast_t<5>(w, row_bytes, n, a, nt, out, r0, r1);
        else if (kb == 6) rows_tqp_fast_t<6>(w, row_bytes, n, a, nt, out, r0, r1);
        else rows_tqp_fast_t<7>(w, row_bytes, n, a, nt, out, r0, r1);
        return;
    }
    if (kb == 5) rows_tqp_t<5>(w, row_bytes, n, a, nt, out, r0, r1);
    else if (kb == 6) rows_tqp_t<6>(w, row_bytes, n, a, nt, out, r0, r1);
    else rows_tqp_t<7>(w, row_bytes, n, a, nt, out, r0, r1);
}

// Explicit selector for the single-matrix Down dispatcher and in-process
// A/B/C benchmark. Leave tq_rows_avx2 (also used by Gate+Up) unchanged.
bool tq_rows_avx2_down(TqDownKernel mode, const int16_t* table, const uint8_t* w,
                       size_t row_bytes, int n, const TqAct* const* a, int nt,
                       float* const* out, int r0, int r1) {
#if STRATA_AVXVNNI && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    if (!tq_vnni_on() || n <= 0 || n > kTqMaxN || n % 128 != 0 ||
        row_bytes < (size_t)(n / 128) * 34 || nt < 1 || nt > kTqMaxTokens ||
        r0 < 0 || r1 < r0) return false;
    if (mode == TqDownKernel::down_nb5) {
        // The fixed-displacement kernels require the real Down stride.
        // Padded rows and all other dimensions retain the generic PAIR_V2.
        if (n == 640 && row_bytes == 170) {
            if (nt == 1 || nt == 2) {
                const int end = r1 - ((r1 - r0) & 3);
                if (nt == 1) vnni::down_nb5_quad<1>(table,w,a,out,r0,end);
                else vnni::down_nb5_quad<2>(table,w,a,out,r0,end);
                r0 = end;
            } else if (nt == 3 || nt == 4 || nt == 6) {
                const int end = r1 - ((r1 - r0) & 1);
                switch (nt) {
                    case 3: vnni::down_nb5_pair<3>(table,w,a,out,r0,end); break;
                    case 4: vnni::down_nb5_pair<4>(table,w,a,out,r0,end); break;
                    case 6: vnni::down_nb5_pair<6>(table,w,a,out,r0,end); break;
                }
                r0 = end;
            }
        }
        if (r0 == r1) return true;
        // For a four-row tile, a two-row remainder uses the prior generic
        // pair; its odd single-row tail is handled by WIDE as before.
        mode = TqDownKernel::pair_v2;
    }
    if (mode == TqDownKernel::pair_v2) {
        const int end = r1 - ((r1 - r0) & 1);
        switch (nt) {
            case 1: vnni::down_pair_tile<1>(table,w,row_bytes,n,a,out,r0,end); break;
            case 2: vnni::down_pair_tile<2>(table,w,row_bytes,n,a,out,r0,end); break;
            case 3: vnni::down_pair_tile<3>(table,w,row_bytes,n,a,out,r0,end); break;
            case 4: vnni::down_pair_tile<4>(table,w,row_bytes,n,a,out,r0,end); break;
            case 6: vnni::down_pair_tile<6>(table,w,row_bytes,n,a,out,r0,end); break;
            default: break;
        }
        if (nt <= 4 || nt == 6) r0 = end;
        if (r0 == r1) return true;
    } else if (mode == TqDownKernel::pair) {
        if (nt == 3) { vnni::rows_pair_t<3>(table,w,row_bytes,n,a,nt,out,r0,r1); return true; }
        if (nt == 4) { vnni::rows_pair_t<4>(table,w,row_bytes,n,a,nt,out,r0,r1); return true; }
        if (nt == 6) { vnni::rows_pair_t<6>(table,w,row_bytes,n,a,nt,out,r0,r1); return true; }
    } else if (mode != TqDownKernel::wide) return false;
    if (nt == 3) vnni::rows_t<8,3>(table,w,row_bytes,n,a,nt,out,r0,r1);
    else if (nt == 4) vnni::rows_t<8,4>(table,w,row_bytes,n,a,nt,out,r0,r1);
    else if (nt == 6) vnni::rows_t<8,6>(table,w,row_bytes,n,a,nt,out,r0,r1);
    else vnni::rows_t<8>(table,w,row_bytes,n,a,nt,out,r0,r1);
    return true;
#else
    (void)mode; (void)table; (void)w; (void)row_bytes; (void)n;
    (void)a; (void)nt; (void)out; (void)r0; (void)r1;
    return false;
#endif
}

void tq_rows_avx2(int kb, const int16_t* table, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt,
                  float* const* out, int r0, int r1) {
#if STRATA_AVXVNNI
    // Gyro-M's TQ2_T: signed 16-bit products, with the same non-saturating 32-bit sum and reduction order.
    if (kb == 8 && tq_vnni_on()) {
        // Fixed token counts let the compiler keep the narrow window's accumulators in registers.
        // Paired rows have priority when explicitly requested; odd tails use fixed single rows.
        if (tq_vnni_pair_on()) {
            if (nt == 3) { vnni::rows_pair_t<3>(table, w, row_bytes, n, a, nt, out, r0, r1); return; }
            if (nt == 4) { vnni::rows_pair_t<4>(table, w, row_bytes, n, a, nt, out, r0, r1); return; }
            if (nt == 6) { vnni::rows_pair_t<6>(table, w, row_bytes, n, a, nt, out, r0, r1); return; }
        }
        if (tq_vnni_wide_on()) {
            if (nt == 3) { vnni::rows_t<8, 3>(table, w, row_bytes, n, a, nt, out, r0, r1); return; }
            if (nt == 4) { vnni::rows_t<8, 4>(table, w, row_bytes, n, a, nt, out, r0, r1); return; }
            if (nt == 6) { vnni::rows_t<8, 6>(table, w, row_bytes, n, a, nt, out, r0, r1); return; }
        }
        const bool narrow = tq_vnni_narrow_on();
        if (narrow && nt == 1)
            vnni::rows_t<8, 1>(table, w, row_bytes, n, a, nt, out, r0, r1);
        else if (narrow && nt == 2)
            vnni::rows_t<8, 2>(table, w, row_bytes, n, a, nt, out, r0, r1);
        else
            vnni::rows_t<8>(table, w, row_bytes, n, a, nt, out, r0, r1);
        return;
    }
#endif
    if (kb == 8) plain::rows_t<8>(table, w, row_bytes, n, a, nt, out, r0, r1);
    else if (kb == 6) plain::rows_t<6>(table, w, row_bytes, n, a, nt, out, r0, r1);
    else if (kb == 5) plain::rows_t<5>(table, w, row_bytes, n, a, nt, out, r0, r1);   // experimental TQK5X
    else if (kb == 4) plain::rows_t<4>(table, w, row_bytes, n, a, nt, out, r0, r1);   // experimental TQK4X
    else plain::rows_t<7>(table, w, row_bytes, n, a, nt, out, r0, r1);
}

}  // namespace strata::kernels::cpu::tq_detail
