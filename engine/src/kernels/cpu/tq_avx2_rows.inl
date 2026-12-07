// Trellis dot rows, compiled as AVX2 and optionally as AVX-VNNI.
template <int KB, int FixedTokens = 0>
STRATA_TQ_ROW_FN void rows_t(const int16_t* table, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int tokens, float* const* out, int r0,
            int r1) {
    const int nt = FixedTokens > 0 ? FixedTokens : tokens;
    const int nb = n / 128;
    constexpr size_t bsz = 2 + 4 * KB;
    const long long* tab = (const long long*) table;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + (size_t) r * row_bytes;
        __m128 acc[kTqMaxTokens];
        for (int t = 0; t < nt; ++t) acc[t] = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = x + (size_t) i * bsz;
            const uint8_t* qs = blk + 2;
            const uint64_t wr = tq_wrap<KB>(qs);
            __m256i wv[8];   // wv[m] = weights 16m .. 16m+15 (states 4m .. 4m+3)
#if defined(__GNUC__)
#pragma GCC unroll 8
#endif
            for (int m = 0; m < 8; ++m)
                wv[m] = rows4(tab, tq_state<KB>(qs, wr, 4 * m), tq_state<KB>(qs, wr, 4 * m + 1),
                              tq_state<KB>(qs, wr, 4 * m + 2), tq_state<KB>(qs, wr, 4 * m + 3));
            const __m128 dx = _mm_set1_ps(tq_half_to_float(tq_ld16(blk)));
            for (int t = 0; t < nt; ++t) {
                const __m256i* q = (const __m256i*) (a[t]->q + 128 * i);
                __m256i p[4];
#if defined(__GNUC__)
#pragma GCC unroll 4
#endif
                for (int group = 0; group < 4; ++group) {
                    const int first = 2 * group;
                    const __m256i low = _mm256_madd_epi16(wv[first], _mm256_load_si256(q + first));
#if STRATA_TQ_ROW_VNNI
                    p[group] = _mm256_dpwssd_avx_epi32(low, wv[first + 1], _mm256_load_si256(q + first + 1));
#else
                    p[group] = _mm256_add_epi32(low, _mm256_madd_epi16(wv[first + 1], _mm256_load_si256(q + first + 1)));
#endif
                }
                // per 128-bit lane [p0, p1, p2, p3] partial sums, then the two lanes added: S[0..3], exact
                const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(p[0], p[1]), _mm256_hadd_epi32(p[2], p[3]));
                const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
                const __m128 sc = _mm_mul_ps(dx, _mm_loadu_ps(a[t]->d + 4 * i));
                acc[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(s), sc, acc[t]);
            }
        }
        for (int t = 0; t < nt; ++t) {
            alignas(16) float v[4];
            _mm_store_ps(v, acc[t]);
            out[t][r] = ((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 8192.0f);
        }
    }
}

#undef STRATA_TQ_ROW_VNNI
#undef STRATA_TQ_ROW_FN
