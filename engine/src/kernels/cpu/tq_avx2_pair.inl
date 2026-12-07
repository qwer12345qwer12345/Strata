// Optional two-row experiment: process a group of 32 weights from each row,
// sharing its two activation loads. The four exact int32 group sums are staged
// before the original per-row floating-point chain. No persistent cache.
template<int NT>
STRATA_PAIR_FN void rows_pair_t(const int16_t* table, const uint8_t* w, size_t row_bytes, int n,
                              const TqAct* const* a, int tokens, float* const* out, int r0, int r1) {
    const long long* tab = (const long long*) table;
    const int nb = n / 128;
    for (int r = r0; r + 1 < r1; r += 2) {
        const uint8_t* x0 = w + (size_t) r * row_bytes;
        const uint8_t* x1 = x0 + row_bytes;
        __m256 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b0 = x0 + (size_t) i * 34;
            const uint8_t* b1 = x1 + (size_t) i * 34;
            // 4 x 2 exact int32 sums per token: interleaved by row.
            alignas(32) int32_t sums[NT][8];
            for (int g = 0; g < 4; ++g) {
                const int k = 8 * g;
                const uint8_t* q0 = b0 + 2;
                const uint8_t* q1 = b1 + 2;
                const __m256i w00 = rows4(tab, tq_state<8>(q0, 0, k), tq_state<8>(q0, 0, k+1), tq_state<8>(q0, 0, k+2), tq_state<8>(q0, 0, k+3));
                const __m256i w01 = rows4(tab, tq_state<8>(q0, 0, k+4), tq_state<8>(q0, 0, k+5), tq_state<8>(q0, 0, k+6), tq_state<8>(q0, 0, k+7));
                const __m256i w10 = rows4(tab, tq_state<8>(q1, 0, k), tq_state<8>(q1, 0, k+1), tq_state<8>(q1, 0, k+2), tq_state<8>(q1, 0, k+3));
                const __m256i w11 = rows4(tab, tq_state<8>(q1, 0, k+4), tq_state<8>(q1, 0, k+5), tq_state<8>(q1, 0, k+6), tq_state<8>(q1, 0, k+7));
                for (int t = 0; t < NT; ++t) {
                    const __m256i* q = (const __m256i*) (a[t]->q + 128*i + 32*g);
                    const __m256i lo = _mm256_load_si256(q);
                    const __m256i hi = _mm256_load_si256(q+1);
                    const __m256i p0lo = _mm256_madd_epi16(w00, lo);
                    const __m256i p1lo = _mm256_madd_epi16(w10, lo);
#if STRATA_PAIR_VNNI
                    const __m256i p0 = _mm256_dpwssd_avx_epi32(p0lo, w01, hi);
                    const __m256i p1 = _mm256_dpwssd_avx_epi32(p1lo, w11, hi);
#else
                    const __m256i p0 = _mm256_add_epi32(p0lo, _mm256_madd_epi16(w01, hi));
                    const __m256i p1 = _mm256_add_epi32(p1lo, _mm256_madd_epi16(w11, hi));
#endif
                    const __m256i h0 = _mm256_hadd_epi32(p0, p1);
                    const __m256i h1 = _mm256_hadd_epi32(h0, h0);
                    const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(h1), _mm256_extracti128_si256(h1, 1));
                    _mm_storel_epi64((__m128i*) (sums[t] + 2*g), s);
                }
            }
            const __m256 dx = _mm256_set_m128(_mm_set1_ps(tq_half_to_float(tq_ld16(b1))), _mm_set1_ps(tq_half_to_float(tq_ld16(b0))));
            const __m256i order = _mm256_setr_epi32(0,2,4,6,1,3,5,7);
            for (int t = 0; t < NT; ++t) {
                const __m256i si = _mm256_permutevar8x32_epi32(_mm256_load_si256((const __m256i*) sums[t]), order);
                const __m128 d = _mm_loadu_ps(a[t]->d + 4*i);
                const __m256 sc = _mm256_mul_ps(dx, _mm256_set_m128(d,d));
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(si), sc, acc[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            alignas(32) float v[8];
            _mm256_store_ps(v, acc[t]);
            out[t][r] = ((v[0]+v[1])+(v[2]+v[3]))*(1.0f/8192.0f);
            out[t][r+1] = ((v[4]+v[5])+(v[6]+v[7]))*(1.0f/8192.0f);
        }
    }
    if ((r1-r0)&1) rows_t<8,NT>(table,w,row_bytes,n,a,tokens,out,r1-1,r1);
}
#undef STRATA_PAIR_FN
#undef STRATA_PAIR_VNNI
