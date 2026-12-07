// TQ2_T only: two matrices, one activation load per 16 values and token.
// Layout of the packed accumulator: g0,u0,g1,u1 | g2,u2,g3,u3.
// Fixed token tiles keep both dot chains live without a per-block integer
// staging array. Each token sees blocks in the original order.
// Included only for GNU-style x86 compilers with AVX-VNNI support.
#define STRATA_GU_INLINE __attribute__((target("avxvnni"), always_inline)) inline
#define STRATA_GU_FN __attribute__((target("avxvnni"), noinline))

STRATA_GU_INLINE __m256i gu_weights(const long long* tab, const uint8_t* qs, int k) {
    return rows4(tab, tq_state<8>(qs, 0, k), tq_state<8>(qs, 0, k+1),
                 tq_state<8>(qs, 0, k+2), tq_state<8>(qs, 0, k+3));
}

STRATA_GU_INLINE __m128i gu_group(__m256i g0, __m256i g1, __m256i u0, __m256i u1,
                                  const int16_t* q) {
    __m256i lo = _mm256_load_si256((const __m256i*) q);
    __m256i hi = _mm256_load_si256((const __m256i*) (q+16));
    // Keep both activation loads in registers rather than folding each into
    // two independent memory operands. No generated instruction here.
    asm volatile("" : "+x"(lo), "+x"(hi));
    __m256i pg = _mm256_madd_epi16(g0, lo), pu = _mm256_madd_epi16(u0, lo);
    // Force the VEX encoding, including on Clang versions which expand the
    // intrinsic to madd+add. Both operands are live registers shared by GU.
    asm("%{vex%} {vpdpwssd %2, %1, %0|vpdpwssd %0, %1, %2}" : "+x"(pg) : "x"(g1), "x"(hi));
    asm("%{vex%} {vpdpwssd %2, %1, %0|vpdpwssd %0, %1, %2}" : "+x"(pu) : "x"(u1), "x"(hi));
    const __m256i h = _mm256_hadd_epi32(pg, pu);
    const __m256i hh = _mm256_hadd_epi32(h, h);
    return _mm_add_epi32(_mm256_castsi256_si128(hh), _mm256_extracti128_si256(hh, 1));
}

template<int Group, int NT>
STRATA_GU_INLINE void gu_stage(const long long* tab, const uint8_t* g, const uint8_t* u,
                               const TqAct* const* a, int i, __m256i (&s)[NT]) {
    constexpr int k = 8 * Group;
    const __m256i g0 = gu_weights(tab, g, k), g1 = gu_weights(tab, g, k+4);
    const __m256i u0 = gu_weights(tab, u, k), u1 = gu_weights(tab, u, k+4);
#pragma GCC unroll 4
    for (int t=0; t<NT; ++t) {
        const __m128i v = gu_group(g0, g1, u0, u1, a[t]->q + 128*i + 32*Group);
        if constexpr (Group == 0) s[t] = _mm256_castsi128_si256(v);
        if constexpr (Group == 1) s[t] = _mm256_blend_epi32(s[t], _mm256_castsi128_si256(v), 0x0c);
        if constexpr (Group == 2) s[t] = _mm256_inserti128_si256(s[t], v, 1);
        if constexpr (Group == 3) s[t] = _mm256_blend_epi32(s[t], _mm256_broadcastq_epi64(v), 0xc0);
        // Bound the live decode window; particularly important on Clang,
        // which otherwise hoists lookups from later groups.
        asm volatile("" : "+x"(s[t]) : : "memory");
    }
}

template<int NT>
STRATA_GU_FN void gu_tile(const int16_t* table, const uint8_t* gate, const uint8_t* up,
                          size_t row_bytes, int n, const TqAct* const* a,
                          float* const* gp, float* const* upout, int r0, int r1) {
    static_assert(NT >= 1 && NT <= 4);
    const long long* tab = (const long long*) table;
    const int nb = n / 128;
    for (int r=r0; r<r1; ++r) {
        const uint8_t* g = gate + (size_t)r*row_bytes;
        const uint8_t* u = up + (size_t)r*row_bytes;
        __m256 acc[NT];
        for (int t=0; t<NT; ++t) acc[t] = _mm256_setzero_ps();
        for (int i=0; i<nb; ++i, g+=34, u+=34) {
            __m256i s[NT];
            gu_stage<0>(tab,g+2,u+2,a,i,s);
            gu_stage<1>(tab,g+2,u+2,a,i,s);
            gu_stage<2>(tab,g+2,u+2,a,i,s);
            gu_stage<3>(tab,g+2,u+2,a,i,s);
            const __m128 dx2 = _mm_unpacklo_ps(_mm_set1_ps(tq_half_to_float(tq_ld16(g))),
                                                _mm_set1_ps(tq_half_to_float(tq_ld16(u))));
            const __m256 dx = _mm256_set_m128(dx2, dx2);
#pragma GCC unroll 4
            for (int t=0; t<NT; ++t) {
                const __m128 d = _mm_loadu_ps(a[t]->d + 4*i);
                const __m256 ds = _mm256_set_m128(_mm_unpackhi_ps(d,d), _mm_unpacklo_ps(d,d));
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s[t]), _mm256_mul_ps(dx,ds), acc[t]);
            }
        }
        for (int t=0; t<NT; ++t) {
            const __m128 l = _mm256_castps256_ps128(acc[t]), h = _mm256_extractf128_ps(acc[t],1);
            const __m128 total = _mm_mul_ps(_mm_add_ps(_mm_add_ps(l,_mm_movehl_ps(l,l)),
                                                      _mm_add_ps(h,_mm_movehl_ps(h,h))), _mm_set1_ps(1.0f/8192.0f));
            gp[t][r] = _mm_cvtss_f32(total);
            upout[t][r] = _mm_cvtss_f32(_mm_shuffle_ps(total,total,1));
        }
    }
}
#undef STRATA_GU_FN
#undef STRATA_GU_INLINE
