// TQ2_T: one decode per compressed block and matrix, one activation load per
// 16 values and token. GNU x86-64 inline asm fixes the architectural register
// allocation across the complete block loop (XMM and YMM names alias).
// Finite fp16 scales are converted exactly by F16C, including signed zero and
// subnormals. The four independent group FMA chains are never reassociated.
#define GU_STR_(x) #x
#define GU_STR(x) GU_STR_(x)
#define GU_Y(r) "%%ymm" GU_STR(r)
#define GU_X(r) "%%xmm" GU_STR(r)
#define GU_N "\n\t"
// Extract four overlapping states from a single 5-byte window, in reverse
// order.  The first and last windows use only in-block loads (wrap at 0).
#define GU_WIN0(b) \
    "movl 2(%[" #b "]), %%eax" GU_N "bswap %%eax" GU_N \
    "movzbl 33(%[" #b "]), %%r11d" GU_N "shlq $32, %%r11" GU_N \
    "orq %%rax, %%r11" GU_N
#define GU_WIN(b,k) \
    "movq " GU_STR(k) "+1(%[" #b "]), %%r11" GU_N \
    "bswap %%r11" GU_N "shrq $24, %%r11" GU_N
#define GU_WIN_LAST(b) "movq 26(%[" #b "]), %%r11" GU_N "bswap %%r11" GU_N
#define GU_INDEX "movl %%r11d, %%eax" GU_N "andl $32767, %%eax" GU_N
#define GU_NEXT "shrq $8, %%r11" GU_N GU_INDEX
#define GU_LUT(w,mask) \
    "vpbroadcastq (%[tab],%%rax,8), %%ymm12" GU_N \
    "vpblendd $" GU_STR(mask) ", %%ymm12, " GU_Y(w) ", " GU_Y(w) GU_N
#define GU_FROM_WIN(w) GU_INDEX \
    "vpbroadcastq (%[tab],%%rax,8), " GU_Y(w) GU_N \
    GU_NEXT GU_LUT(w,48) GU_NEXT GU_LUT(w,12) GU_NEXT GU_LUT(w,3)
#define GU_WEIGHT0(b,w) GU_WIN0(b) GU_FROM_WIN(w)
#define GU_WEIGHT(b,k,w) GU_WIN(b,k) GU_FROM_WIN(w)
#define GU_WEIGHT_LAST(b,w) GU_WIN_LAST(b) GU_FROM_WIN(w)
#define GU_WEIGHTS0 \
    GU_WEIGHT0(g,8) GU_WEIGHT(g,4,9) \
    GU_WEIGHT0(u,10) GU_WEIGHT(u,4,11)
#define GU_WEIGHTS(k) \
    GU_WEIGHT(g,k,8) GU_WEIGHT(g,k+4,9) \
    GU_WEIGHT(u,k,10) GU_WEIGHT(u,k+4,11)
#define GU_WEIGHTS_LAST \
    GU_WEIGHT(g,24,8) GU_WEIGHT_LAST(g,9) \
    GU_WEIGHT(u,24,10) GU_WEIGHT_LAST(u,11)
#define GU_DOT_TO(t,k,d) \
    "movq " GU_STR(t) "*8(%[act]), %%rcx" GU_N \
    "vmovdqa " GU_STR(k) "*64(%%rcx,%[qoff]), %%ymm12" GU_N \
    "vpmaddwd %%ymm8, %%ymm12, %%ymm13" GU_N \
    "vpmaddwd %%ymm10, %%ymm12, %%ymm12" GU_N \
    "vmovdqa " GU_STR(k) "*64+32(%%rcx,%[qoff]), %%ymm14" GU_N \
    "%{vex%} vpdpwssd %%ymm9, %%ymm14, %%ymm13" GU_N \
    "%{vex%} vpdpwssd %%ymm11, %%ymm14, %%ymm12" GU_N \
    "vpunpckldq %%ymm12, %%ymm13, %%ymm14" GU_N \
    "vpunpckhdq %%ymm12, %%ymm13, %%ymm13" GU_N \
    "vpaddd %%ymm14, %%ymm13, %%ymm13" GU_N \
    "vextracti128 $1, %%ymm13, %%xmm14" GU_N \
    "vpaddd %%xmm14, %%xmm13, " GU_X(d) GU_N
#define GU_DOT(t,k) GU_DOT_TO(t,k,13)
// The dot result is [G_even,U_even,G_odd,U_odd] in XMM13. The
// two qword halves hold disjoint exact integer partial sums. Pair two
// groups with unpack-low/high and vertical add, producing [G0,U0,G1,U1].
#define GU_PAIR_SUM_TO(prev,d) \
    "vpunpcklqdq %%xmm13, " GU_X(prev) ", %%xmm12" GU_N \
    "vpunpckhqdq %%xmm13, " GU_X(prev) ", %%xmm13" GU_N \
    "vpaddd %%xmm12, %%xmm13, " GU_X(d) GU_N
#define GU_PAIR_SUM(prev) GU_PAIR_SUM_TO(prev,13)
// For 1..4 tokens, stage exact integer pairs in YMM4..7, then one FMA
// per token per 128-weight block. No integer staging stores.
#define GU_STAGE0(t,s) GU_DOT_TO(t,0,s)
#define GU_STAGE1(t,s) GU_DOT(t,1) GU_PAIR_SUM_TO(s,s)
#define GU_STAGE2(t,s) GU_DOT(t,2) "vinserti128 $1, %%xmm13, " GU_Y(s) ", " GU_Y(s) GU_N
#define GU_STAGE3(t,s) GU_DOT(t,3) \
    "vextracti128 $1, " GU_Y(s) ", %%xmm14" GU_N \
    GU_PAIR_SUM(14) \
    "vinserti128 $1, %%xmm13, " GU_Y(s) ", " GU_Y(s) GU_N
#define GU_SCALE(w) \
    "movzwl (%[g]), %%eax" GU_N \
    "movzwl (%[u]), %%edx" GU_N \
    "shll $16, %%edx" GU_N \
    "orl %%edx, %%eax" GU_N \
    "vmovd %%eax, %%xmm15" GU_N \
    "vpbroadcastd %%xmm15, %%xmm15" GU_N \
    "vcvtph2ps %%xmm15, " GU_Y(w) GU_N \
    "movq %[qoff], %%rdx" GU_N \
    "shrq $4, %%rdx" GU_N
#define GU_FMA_AT(t,s,w) \
    "movq " GU_STR(t) "*8(%[act]), %%rcx" GU_N \
    "vmovups %c[ds](%%rcx,%%rdx), %%xmm12" GU_N \
    "vunpcklps %%xmm12, %%xmm12, %%xmm13" GU_N \
    "vunpckhps %%xmm12, %%xmm12, %%xmm12" GU_N \
    "vinsertf128 $1, %%xmm12, %%ymm13, %%ymm13" GU_N \
    "vmulps " GU_Y(w) ", %%ymm13, %%ymm13" GU_N \
    "vcvtdq2ps " GU_Y(s) ", " GU_Y(s) GU_N \
    "vfmadd231ps %%ymm13, " GU_Y(s) ", " GU_Y(t) GU_N
#define GU_FMA(t,s) GU_FMA_AT(t,s,15)
// At six tokens, two tokens share a YMM, separately for groups 0/1
// and 2/3. Six FP accumulators and three integer staging vectors suffice.
// Each dot reduces across lanes into two partial pairs. Pair adjacent
// groups with XMM unpack/vertical add, preserving the packed FP layout.
#define GU_PACK_E(t,s,k) GU_DOT_TO(t,k,s)
#define GU_PACK_O(t,s,k) GU_DOT(t,k) \
    "vinserti128 $1, %%xmm13, " GU_Y(s) ", " GU_Y(s) GU_N
#define GU_JOIN_E(t,s,k) GU_DOT(t,k) GU_PAIR_SUM(s) \
    "vinserti128 $0, %%xmm13, " GU_Y(s) ", " GU_Y(s) GU_N
#define GU_JOIN_O(t,s,k) GU_DOT(t,k) \
    "vextracti128 $1, " GU_Y(s) ", %%xmm14" GU_N \
    GU_PAIR_SUM(14) \
    "vinserti128 $1, %%xmm13, " GU_Y(s) ", " GU_Y(s) GU_N
#define GU_PACK(k) \
    GU_PACK_E(0,6,k) GU_PACK_O(1,6,k) \
    GU_PACK_E(2,7,k) GU_PACK_O(3,7,k) \
    GU_PACK_E(4,15,k) GU_PACK_O(5,15,k)
#define GU_JOIN(k) \
    GU_JOIN_E(0,6,k) GU_JOIN_O(1,6,k) \
    GU_JOIN_E(2,7,k) GU_JOIN_O(3,7,k) \
    GU_JOIN_E(4,15,k) GU_JOIN_O(5,15,k)
#define GU_PAIR_FMA(t0,t1,s,acc,k) \
    "movq " GU_STR(t0) "*8(%[act]), %%rcx" GU_N \
    "vmovq %c[ds]+" GU_STR(k) "*4(%%rcx,%%rdx), %%xmm12" GU_N \
    "vunpcklps %%xmm12, %%xmm12, %%xmm12" GU_N \
    "movq " GU_STR(t1) "*8(%[act]), %%rcx" GU_N \
    "vmovq %c[ds]+" GU_STR(k) "*4(%%rcx,%%rdx), %%xmm13" GU_N \
    "vunpcklps %%xmm13, %%xmm13, %%xmm13" GU_N \
    "vinsertf128 $1, %%xmm13, %%ymm12, %%ymm12" GU_N \
    "vmulps %%ymm8, %%ymm12, %%ymm12" GU_N \
    "vcvtdq2ps " GU_Y(s) ", " GU_Y(s) GU_N \
    "vfmadd231ps %%ymm12, " GU_Y(s) ", " GU_Y(acc) GU_N
#define GU_DX8 "vmovq %%r10, %%xmm8" GU_N "vpbroadcastq %%xmm8, %%ymm8" GU_N
#define GU_T1(m) m(0,4)
#define GU_T2(m) GU_T1(m) m(1,5)
#define GU_T3(m) GU_T2(m) m(2,6)
#define GU_T4(m) GU_T3(m) m(3,7)
#define GU_T6(m) m(0,0) m(1,0) m(2,0) m(3,0) m(4,0) m(5,0)
#define GU_ZERO(t,s) "vxorps " GU_Y(t) ", " GU_Y(t) ", " GU_Y(t) GU_N
#define GU_END(t,s) \
    "vextractf128 $1, " GU_Y(t) ", %%xmm13" GU_N \
    "vmovhlps " GU_X(t) ", " GU_X(t) ", %%xmm12" GU_N \
    "vaddps %%xmm12, " GU_X(t) ", %%xmm12" GU_N \
    "vmovhlps %%xmm13, %%xmm13, %%xmm14" GU_N \
    "vaddps %%xmm14, %%xmm13, %%xmm13" GU_N \
    "vaddps %%xmm13, %%xmm12, %%xmm12" GU_N \
    "vmulps %%xmm15, %%xmm12, %%xmm12" GU_N \
    "movq " GU_STR(t) "*8(%[gp]), %%rcx" GU_N \
    "vmovss %%xmm12, (%%rcx,%[row],4)" GU_N \
    "movq " GU_STR(t) "*8(%[up]), %%rcx" GU_N \
    "vshufps $85, %%xmm12, %%xmm12, %%xmm12" GU_N \
    "vmovss %%xmm12, (%%rcx,%[row],4)" GU_N
#define GU_STORE(t,x) \
    "movq " GU_STR(t) "*8(%[gp]), %%rcx" GU_N \
    "vmovss " GU_X(x) ", (%%rcx,%[row],4)" GU_N \
    "movq " GU_STR(t) "*8(%[up]), %%rcx" GU_N \
    "vshufps $85, " GU_X(x) ", " GU_X(x) ", " GU_X(x) GU_N \
    "vmovss " GU_X(x) ", (%%rcx,%[row],4)" GU_N
#define GU_END_PAIR(t0,t1,a0,a1) \
    "vpermilps $78, " GU_Y(a0) ", %%ymm12" GU_N \
    "vaddps %%ymm12, " GU_Y(a0) ", %%ymm12" GU_N \
    "vpermilps $78, " GU_Y(a1) ", %%ymm13" GU_N \
    "vaddps %%ymm13, " GU_Y(a1) ", %%ymm13" GU_N \
    "vaddps %%ymm13, %%ymm12, %%ymm12" GU_N \
    "vmulps %%ymm15, %%ymm12, %%ymm12" GU_N \
    "vextractf128 $1, %%ymm12, %%xmm13" GU_N \
    GU_STORE(t0,12) GU_STORE(t1,13)
#define GU_LOOP_END \
    "addq $34, %[g]" GU_N "addq $34, %[u]" GU_N \
    "addq $256, %[qoff]" GU_N "decl %k[nb]" GU_N "jnz 1b" GU_N \
    "movl $0x39000000, %%eax" GU_N \
    "vmovd %%eax, %%xmm15" GU_N "vbroadcastss %%xmm15, %%ymm15" GU_N
#define GU_BODY(T) T(GU_ZERO) "1:" GU_N \
    GU_WEIGHTS0 T(GU_STAGE0) GU_WEIGHTS(8) T(GU_STAGE1) \
    GU_WEIGHTS(16) T(GU_STAGE2) GU_WEIGHTS_LAST T(GU_STAGE3) \
    GU_SCALE(15) T(GU_FMA) GU_LOOP_END T(GU_END)
#define GU_BODY6 GU_T6(GU_ZERO) "1:" GU_N GU_SCALE(15) \
    "vmovq %%xmm15, %%r10" GU_N \
    GU_WEIGHTS0 GU_PACK(0) GU_WEIGHTS(8) GU_JOIN(1) \
    GU_DX8 GU_PAIR_FMA(0,1,6,0,0) GU_PAIR_FMA(2,3,7,1,0) GU_PAIR_FMA(4,5,15,2,0) \
    GU_WEIGHTS(16) GU_PACK(2) GU_WEIGHTS_LAST GU_JOIN(3) \
    GU_DX8 GU_PAIR_FMA(0,1,6,3,2) GU_PAIR_FMA(2,3,7,4,2) GU_PAIR_FMA(4,5,15,5,2) \
    GU_LOOP_END GU_END_PAIR(0,1,0,3) GU_END_PAIR(2,3,1,4) GU_END_PAIR(4,5,2,5)
#define GU_ASM(body) asm volatile(body \
    : [g] "+&r"(g), [u] "+&r"(u), [qoff] "+&r"(qoff), [nb] "+&r"(nb) \
    : [tab] "r"(table), [act] "r"(a), [gp] "r"(gp), [up] "r"(upout), \
      [row] "r"((size_t)r), [ds] "i"(offsetof(TqAct,d)) \
    : "rax", "rcx", "rdx", "r10", "r11", "cc", "memory", \
      "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", \
      "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15")

template<int NT>
__attribute__((target("avxvnni"), noinline))
void gu_tile(const int16_t* table, const uint8_t* gate, const uint8_t* up,
             size_t row_bytes, int n, const TqAct* const* a,
             float* const* gp, float* const* upout, int r0, int r1) {
    static_assert(NT == 1 || NT == 2 || NT == 3 || NT == 4 || NT == 6);
    static_assert(offsetof(TqAct,q) == 0);
    for (int r=r0; r<r1; ++r) {
        const uint8_t* g=gate+(size_t)r*row_bytes;
        const uint8_t* u=up+(size_t)r*row_bytes;
        size_t qoff=0;
        int nb=n/128;
        if constexpr(NT==1) { GU_ASM(GU_BODY(GU_T1)); }
        if constexpr(NT==2) { GU_ASM(GU_BODY(GU_T2)); }
        if constexpr(NT==3) { GU_ASM(GU_BODY(GU_T3)); }
        if constexpr(NT==4) { GU_ASM(GU_BODY(GU_T4)); }
        if constexpr(NT==6) { GU_ASM(GU_BODY6); }
    }
}
// PIPE=1: at the last token of group k, the old weight registers die
// individually at the four dot instructions. Reuse each immediately for
// one state of Gate-low(k+1), so four independent LUT requests overlap
// the last dot/reduction. No extra weight loads; peak liveness stays <=16.
// The next state window is entirely inside the current 34-byte block.
#define GU_PIPE_DOT_TO(t,k,d) \
    GU_WIN(g,k*8+8) GU_INDEX \
    "movq " GU_STR(t) "*8(%[act]), %%rcx" GU_N \
    "vmovdqa " GU_STR(k) "*64(%%rcx,%[qoff]), %%ymm12" GU_N \
    "vpmaddwd %%ymm8, %%ymm12, %%ymm13" GU_N \
    "vpbroadcastq (%[tab],%%rax,8), %%ymm8" GU_N \
    "vpmaddwd %%ymm10, %%ymm12, %%ymm12" GU_N \
    GU_NEXT "vpbroadcastq (%[tab],%%rax,8), %%ymm10" GU_N \
    "vmovdqa " GU_STR(k) "*64+32(%%rcx,%[qoff]), %%ymm14" GU_N \
    "%{vex%} vpdpwssd %%ymm9, %%ymm14, %%ymm13" GU_N \
    GU_NEXT "vpbroadcastq (%[tab],%%rax,8), %%ymm9" GU_N \
    "%{vex%} vpdpwssd %%ymm11, %%ymm14, %%ymm12" GU_N \
    GU_NEXT "vpbroadcastq (%[tab],%%rax,8), %%ymm11" GU_N \
    "vpunpckldq %%ymm12, %%ymm13, %%ymm14" GU_N \
    "vpblendd $48, %%ymm10, %%ymm8, %%ymm8" GU_N \
    "vpunpckhdq %%ymm12, %%ymm13, %%ymm13" GU_N \
    "vpblendd $12, %%ymm9, %%ymm8, %%ymm8" GU_N \
    "vpaddd %%ymm14, %%ymm13, %%ymm13" GU_N \
    "vpblendd $3, %%ymm11, %%ymm8, %%ymm8" GU_N \
    "vextracti128 $1, %%ymm13, %%xmm14" GU_N \
    "vpaddd %%xmm14, %%xmm13, " GU_X(d) GU_N
#define GU_PIPE_STAGE0(t,s) GU_PIPE_DOT_TO(t,0,s)
#define GU_PIPE_STAGE1(t,s) GU_PIPE_DOT_TO(t,1,13) GU_PAIR_SUM_TO(s,s)
#define GU_PIPE_STAGE2(t,s) GU_PIPE_DOT_TO(t,2,13) \
    "vinserti128 $1, %%xmm13, " GU_Y(s) ", " GU_Y(s) GU_N
#define GU_PIPE_TAIL(k) \
    GU_WEIGHT(g,k+4,9) GU_WEIGHT(u,k,10) GU_WEIGHT(u,k+4,11)
#define GU_PIPE_TAIL_LAST \
    GU_WEIGHT_LAST(g,9) GU_WEIGHT(u,24,10) GU_WEIGHT_LAST(u,11)
#define GU_PT1(m,last) last(0,4)
#define GU_PT2(m,last) m(0,4) last(1,5)
#define GU_PT3(m,last) GU_T2(m) last(2,6)
#define GU_PT4(m,last) GU_T3(m) last(3,7)
#define GU_PIPE_BODY(T,PT) T(GU_ZERO) "1:" GU_N \
    GU_WEIGHTS0 PT(GU_STAGE0,GU_PIPE_STAGE0) \
    GU_PIPE_TAIL(8) PT(GU_STAGE1,GU_PIPE_STAGE1) \
    GU_PIPE_TAIL(16) PT(GU_STAGE2,GU_PIPE_STAGE2) \
    GU_PIPE_TAIL_LAST T(GU_STAGE3) \
    GU_SCALE(15) T(GU_FMA) GU_LOOP_END T(GU_END)
#define GU_PIPE_PACK(k) \
    GU_PACK_E(0,6,k) GU_PACK_O(1,6,k) \
    GU_PACK_E(2,7,k) GU_PACK_O(3,7,k) \
    GU_PACK_E(4,15,k) GU_PIPE_DOT_TO(5,k,13) \
    "vinserti128 $1, %%xmm13, %%ymm15, %%ymm15" GU_N
#define GU_PIPE_JOIN(k) \
    GU_JOIN_E(0,6,k) GU_JOIN_O(1,6,k) \
    GU_JOIN_E(2,7,k) GU_JOIN_O(3,7,k) \
    GU_JOIN_E(4,15,k) GU_PIPE_DOT_TO(5,k,13) \
    "vextracti128 $1, %%ymm15, %%xmm14" GU_N \
    GU_PAIR_SUM(14) \
    "vinserti128 $1, %%xmm13, %%ymm15, %%ymm15" GU_N
// Keep prefetched Gate-low in YMM8 across the first pair's FP FMA.
#define GU_PIPE_DX11 "vmovq %%r10, %%xmm11" GU_N "vpbroadcastq %%xmm11, %%ymm11" GU_N
#define GU_PIPE_PAIR_FMA(t0,t1,s,acc,k) \
    "movq " GU_STR(t0) "*8(%[act]), %%rcx" GU_N \
    "vmovq %c[ds]+" GU_STR(k) "*4(%%rcx,%%rdx), %%xmm12" GU_N \
    "vunpcklps %%xmm12, %%xmm12, %%xmm12" GU_N \
    "movq " GU_STR(t1) "*8(%[act]), %%rcx" GU_N \
    "vmovq %c[ds]+" GU_STR(k) "*4(%%rcx,%%rdx), %%xmm13" GU_N \
    "vunpcklps %%xmm13, %%xmm13, %%xmm13" GU_N \
    "vinsertf128 $1, %%xmm13, %%ymm12, %%ymm12" GU_N \
    "vmulps %%ymm11, %%ymm12, %%ymm12" GU_N \
    "vcvtdq2ps " GU_Y(s) ", " GU_Y(s) GU_N \
    "vfmadd231ps %%ymm12, " GU_Y(s) ", " GU_Y(acc) GU_N
#define GU_PIPE_BODY6 GU_T6(GU_ZERO) "1:" GU_N GU_SCALE(15) \
    "vmovq %%xmm15, %%r10" GU_N \
    GU_WEIGHTS0 GU_PIPE_PACK(0) GU_PIPE_TAIL(8) GU_PIPE_JOIN(1) \
    GU_PIPE_DX11 GU_PIPE_PAIR_FMA(0,1,6,0,0) GU_PIPE_PAIR_FMA(2,3,7,1,0) GU_PIPE_PAIR_FMA(4,5,15,2,0) \
    GU_PIPE_TAIL(16) GU_PIPE_PACK(2) GU_PIPE_TAIL_LAST GU_JOIN(3) \
    GU_DX8 GU_PAIR_FMA(0,1,6,3,2) GU_PAIR_FMA(2,3,7,4,2) GU_PAIR_FMA(4,5,15,5,2) \
    GU_LOOP_END GU_END_PAIR(0,1,0,3) GU_END_PAIR(2,3,1,4) GU_END_PAIR(4,5,2,5)
template<int NT>
__attribute__((target("avxvnni"), noinline))
void gu_pipe_tile(const int16_t* table, const uint8_t* gate, const uint8_t* up,
             size_t row_bytes, int n, const TqAct* const* a,
             float* const* gp, float* const* upout, int r0, int r1) {
    static_assert(NT == 1 || NT == 2 || NT == 3 || NT == 4 || NT == 6);
    static_assert(offsetof(TqAct,q) == 0);
    for (int r=r0; r<r1; ++r) {
        const uint8_t* g=gate+(size_t)r*row_bytes;
        const uint8_t* u=up+(size_t)r*row_bytes;
        size_t qoff=0;
        int nb=n/128;
        if constexpr(NT==1) { GU_ASM(GU_PIPE_BODY(GU_T1,GU_PT1)); }
        if constexpr(NT==2) { GU_ASM(GU_PIPE_BODY(GU_T2,GU_PT2)); }
        if constexpr(NT==3) { GU_ASM(GU_PIPE_BODY(GU_T3,GU_PT3)); }
        if constexpr(NT==4) { GU_ASM(GU_PIPE_BODY(GU_T4,GU_PT4)); }
        if constexpr(NT==6) { GU_ASM(GU_PIPE_BODY6); }
    }
}
#undef GU_PIPE_BODY6
#undef GU_PIPE_PAIR_FMA
#undef GU_PIPE_DX11
#undef GU_PIPE_JOIN
#undef GU_PIPE_PACK
#undef GU_PIPE_BODY
#undef GU_PT4
#undef GU_PT3
#undef GU_PT2
#undef GU_PT1
#undef GU_PIPE_TAIL_LAST
#undef GU_PIPE_TAIL
#undef GU_PIPE_STAGE2
#undef GU_PIPE_STAGE1
#undef GU_PIPE_STAGE0
#undef GU_PIPE_DOT_TO
#undef GU_ASM
#undef GU_BODY6
#undef GU_BODY
#undef GU_LOOP_END
#undef GU_END
#undef GU_STORE
#undef GU_END_PAIR
#undef GU_DX8
#undef GU_PAIR_FMA
#undef GU_JOIN
#undef GU_PACK
#undef GU_JOIN_O
#undef GU_JOIN_E
#undef GU_PACK_O
#undef GU_PACK_E
#undef GU_PAIR_SUM
#undef GU_PAIR_SUM_TO
#undef GU_ZERO
#undef GU_T6
#undef GU_T4
#undef GU_T3
#undef GU_T2
#undef GU_T1
#undef GU_FMA
#undef GU_FMA_AT
#undef GU_SCALE
#undef GU_STAGE3
#undef GU_STAGE2
#undef GU_STAGE1
#undef GU_STAGE0
#undef GU_DOT
#undef GU_DOT_TO
#undef GU_WEIGHTS
#undef GU_WEIGHTS0
#undef GU_WEIGHT
#undef GU_WEIGHT0
#undef GU_LUT
#undef GU_WEIGHT_LAST
#undef GU_WEIGHTS_LAST
#undef GU_FROM_WIN
#undef GU_NEXT
#undef GU_INDEX
#undef GU_WIN_LAST
#undef GU_WIN
#undef GU_WIN0
#undef GU_N
#undef GU_X
#undef GU_Y
#undef GU_STR
#undef GU_STR_
