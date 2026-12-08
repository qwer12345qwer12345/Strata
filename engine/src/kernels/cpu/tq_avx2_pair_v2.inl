// TQ2_T adjacent output rows. Register schedule adapted from PR #24's
// single-pass cross-matrix kernel, but independent of Gate+Up dispatch.
// Four weight vectors per group, one activation load per 16 values/token.
// XMM and YMM names alias; F16C is exact for finite fp16 scales.
// Each row keeps its original four independent FMA chains.
#define P2_STR_(x) #x
#define P2_STR(x) P2_STR_(x)
#define P2_Y(r) "%%ymm" P2_STR(r)
#define P2_X(r) "%%xmm" P2_STR(r)
#define P2_N "\n\t"
// Extract four overlapping states from a single 5-byte window, in reverse
// order.  The first and last windows use only in-block loads (wrap at 0).
#define P2_WIN0(b) \
    "movl 2(%[" #b "]), %%eax" P2_N "bswap %%eax" P2_N \
    "movzbl 33(%[" #b "]), %%r11d" P2_N "shlq $32, %%r11" P2_N \
    "orq %%rax, %%r11" P2_N
#define P2_WIN(b,k) \
    "movq " P2_STR(k) "+1(%[" #b "]), %%r11" P2_N \
    "bswap %%r11" P2_N "shrq $24, %%r11" P2_N
#define P2_WIN_LAST(b) "movq 26(%[" #b "]), %%r11" P2_N "bswap %%r11" P2_N
#define P2_INDEX "movl %%r11d, %%eax" P2_N "andl $32767, %%eax" P2_N
#define P2_NEXT "shrq $8, %%r11" P2_N P2_INDEX
#define P2_LUT(w,mask) \
    "vpbroadcastq (%[tab],%%rax,8), %%ymm12" P2_N \
    "vpblendd $" P2_STR(mask) ", %%ymm12, " P2_Y(w) ", " P2_Y(w) P2_N
#define P2_FROM_WIN(w) P2_INDEX \
    "vpbroadcastq (%[tab],%%rax,8), " P2_Y(w) P2_N \
    P2_NEXT P2_LUT(w,48) P2_NEXT P2_LUT(w,12) P2_NEXT P2_LUT(w,3)
#define P2_WEIGHT0(b,w) P2_WIN0(b) P2_FROM_WIN(w)
#define P2_WEIGHT(b,k,w) P2_WIN(b,k) P2_FROM_WIN(w)
#define P2_WEIGHT_LAST(b,w) P2_WIN_LAST(b) P2_FROM_WIN(w)
#define P2_WEIGHTS0 \
    P2_WEIGHT0(g,8) P2_WEIGHT(g,4,9) \
    P2_WEIGHT0(u,10) P2_WEIGHT(u,4,11)
#define P2_WEIGHTS(k) \
    P2_WEIGHT(g,k,8) P2_WEIGHT(g,k+4,9) \
    P2_WEIGHT(u,k,10) P2_WEIGHT(u,k+4,11)
#define P2_WEIGHTS_LAST \
    P2_WEIGHT(g,24,8) P2_WEIGHT_LAST(g,9) \
    P2_WEIGHT(u,24,10) P2_WEIGHT_LAST(u,11)
#define P2_DOT_TO(t,k,d) \
    "movq " P2_STR(t) "*8(%[act]), %%rcx" P2_N \
    "vmovdqa " P2_STR(k) "*64(%%rcx,%[qoff]), %%ymm12" P2_N \
    "vpmaddwd %%ymm8, %%ymm12, %%ymm13" P2_N \
    "vpmaddwd %%ymm10, %%ymm12, %%ymm12" P2_N \
    "vmovdqa " P2_STR(k) "*64+32(%%rcx,%[qoff]), %%ymm14" P2_N \
    "%{vex%} vpdpwssd %%ymm9, %%ymm14, %%ymm13" P2_N \
    "%{vex%} vpdpwssd %%ymm11, %%ymm14, %%ymm12" P2_N \
    "vpunpckldq %%ymm12, %%ymm13, %%ymm14" P2_N \
    "vpunpckhdq %%ymm12, %%ymm13, %%ymm13" P2_N \
    "vpaddd %%ymm14, %%ymm13, %%ymm13" P2_N \
    "vextracti128 $1, %%ymm13, %%xmm14" P2_N \
    "vpaddd %%xmm14, %%xmm13, " P2_X(d) P2_N
#define P2_DOT(t,k) P2_DOT_TO(t,k,13)
// The dot result is [R0_even,R1_even,R0_odd,R1_odd] in XMM13. The
// two qword halves hold disjoint exact integer partial sums. Pair two
// groups with unpack-low/high and vertical add, producing [R0g0,R1g0,R0g1,R1g1].
#define P2_PAIR_SUM_TO(prev,d) \
    "vpunpcklqdq %%xmm13, " P2_X(prev) ", %%xmm12" P2_N \
    "vpunpckhqdq %%xmm13, " P2_X(prev) ", %%xmm13" P2_N \
    "vpaddd %%xmm12, %%xmm13, " P2_X(d) P2_N
#define P2_PAIR_SUM(prev) P2_PAIR_SUM_TO(prev,13)
// For 1..4 tokens, stage exact integer pairs in YMM4..7, then one FMA
// per token per 128-weight block. No integer staging stores.
#define P2_STAGE0(t,s) P2_DOT_TO(t,0,s)
#define P2_STAGE1(t,s) P2_DOT(t,1) P2_PAIR_SUM_TO(s,s)
#define P2_STAGE2(t,s) P2_DOT(t,2) "vinserti128 $1, %%xmm13, " P2_Y(s) ", " P2_Y(s) P2_N
#define P2_STAGE3(t,s) P2_DOT(t,3) \
    "vextracti128 $1, " P2_Y(s) ", %%xmm14" P2_N \
    P2_PAIR_SUM(14) \
    "vinserti128 $1, %%xmm13, " P2_Y(s) ", " P2_Y(s) P2_N
#define P2_SCALE(w) \
    "movzwl (%[g]), %%eax" P2_N \
    "movzwl (%[u]), %%edx" P2_N \
    "shll $16, %%edx" P2_N \
    "orl %%edx, %%eax" P2_N \
    "vmovd %%eax, %%xmm15" P2_N \
    "vpbroadcastd %%xmm15, %%xmm15" P2_N \
    "vcvtph2ps %%xmm15, " P2_Y(w) P2_N \
    "movq %[qoff], %%rdx" P2_N \
    "shrq $4, %%rdx" P2_N
#define P2_FMA_AT(t,s,w) \
    "movq " P2_STR(t) "*8(%[act]), %%rcx" P2_N \
    "vmovups %c[ds](%%rcx,%%rdx), %%xmm12" P2_N \
    "vunpcklps %%xmm12, %%xmm12, %%xmm13" P2_N \
    "vunpckhps %%xmm12, %%xmm12, %%xmm12" P2_N \
    "vinsertf128 $1, %%xmm12, %%ymm13, %%ymm13" P2_N \
    "vmulps " P2_Y(w) ", %%ymm13, %%ymm13" P2_N \
    "vcvtdq2ps " P2_Y(s) ", " P2_Y(s) P2_N \
    "vfmadd231ps %%ymm13, " P2_Y(s) ", " P2_Y(t) P2_N
#define P2_FMA(t,s) P2_FMA_AT(t,s,15)
// At six tokens, two tokens share a YMM, separately for groups 0/1
// and 2/3. Six FP accumulators and three integer staging vectors suffice.
// Each dot reduces across lanes into two partial pairs. Pair adjacent
// groups with XMM unpack/vertical add, preserving the packed FP layout.
#define P2_PACK_E(t,s,k) P2_DOT_TO(t,k,s)
#define P2_PACK_O(t,s,k) P2_DOT(t,k) \
    "vinserti128 $1, %%xmm13, " P2_Y(s) ", " P2_Y(s) P2_N
#define P2_JOIN_E(t,s,k) P2_DOT(t,k) P2_PAIR_SUM(s) \
    "vinserti128 $0, %%xmm13, " P2_Y(s) ", " P2_Y(s) P2_N
#define P2_JOIN_O(t,s,k) P2_DOT(t,k) \
    "vextracti128 $1, " P2_Y(s) ", %%xmm14" P2_N \
    P2_PAIR_SUM(14) \
    "vinserti128 $1, %%xmm13, " P2_Y(s) ", " P2_Y(s) P2_N
#define P2_PACK(k) \
    P2_PACK_E(0,6,k) P2_PACK_O(1,6,k) \
    P2_PACK_E(2,7,k) P2_PACK_O(3,7,k) \
    P2_PACK_E(4,15,k) P2_PACK_O(5,15,k)
#define P2_JOIN(k) \
    P2_JOIN_E(0,6,k) P2_JOIN_O(1,6,k) \
    P2_JOIN_E(2,7,k) P2_JOIN_O(3,7,k) \
    P2_JOIN_E(4,15,k) P2_JOIN_O(5,15,k)
#define P2_PAIR_FMA(t0,t1,s,acc,k) \
    "movq " P2_STR(t0) "*8(%[act]), %%rcx" P2_N \
    "vmovq %c[ds]+" P2_STR(k) "*4(%%rcx,%%rdx), %%xmm12" P2_N \
    "vunpcklps %%xmm12, %%xmm12, %%xmm12" P2_N \
    "movq " P2_STR(t1) "*8(%[act]), %%rcx" P2_N \
    "vmovq %c[ds]+" P2_STR(k) "*4(%%rcx,%%rdx), %%xmm13" P2_N \
    "vunpcklps %%xmm13, %%xmm13, %%xmm13" P2_N \
    "vinsertf128 $1, %%xmm13, %%ymm12, %%ymm12" P2_N \
    "vmulps %%ymm8, %%ymm12, %%ymm12" P2_N \
    "vcvtdq2ps " P2_Y(s) ", " P2_Y(s) P2_N \
    "vfmadd231ps %%ymm12, " P2_Y(s) ", " P2_Y(acc) P2_N
#define P2_DX8 "vmovq %%r10, %%xmm8" P2_N "vpbroadcastq %%xmm8, %%ymm8" P2_N
#define P2_T1(m) m(0,4)
#define P2_T2(m) P2_T1(m) m(1,5)
#define P2_T3(m) P2_T2(m) m(2,6)
#define P2_T4(m) P2_T3(m) m(3,7)
#define P2_T6(m) m(0,0) m(1,0) m(2,0) m(3,0) m(4,0) m(5,0)
#define P2_ZERO(t,s) "vxorps " P2_Y(t) ", " P2_Y(t) ", " P2_Y(t) P2_N
#define P2_END(t,s) \
    "vextractf128 $1, " P2_Y(t) ", %%xmm13" P2_N \
    "vmovhlps " P2_X(t) ", " P2_X(t) ", %%xmm12" P2_N \
    "vaddps %%xmm12, " P2_X(t) ", %%xmm12" P2_N \
    "vmovhlps %%xmm13, %%xmm13, %%xmm14" P2_N \
    "vaddps %%xmm14, %%xmm13, %%xmm13" P2_N \
    "vaddps %%xmm13, %%xmm12, %%xmm12" P2_N \
    "vmulps %%xmm15, %%xmm12, %%xmm12" P2_N \
    "movq " P2_STR(t) "*8(%[out]), %%rcx" P2_N \
    "vmovq %%xmm12, (%%rcx,%[row],4)" P2_N
#define P2_STORE(t,x) \
    "movq " P2_STR(t) "*8(%[out]), %%rcx" P2_N \
    "vmovq " P2_X(x) ", (%%rcx,%[row],4)" P2_N
#define P2_END_PAIR(t0,t1,a0,a1) \
    "vpermilps $78, " P2_Y(a0) ", %%ymm12" P2_N \
    "vaddps %%ymm12, " P2_Y(a0) ", %%ymm12" P2_N \
    "vpermilps $78, " P2_Y(a1) ", %%ymm13" P2_N \
    "vaddps %%ymm13, " P2_Y(a1) ", %%ymm13" P2_N \
    "vaddps %%ymm13, %%ymm12, %%ymm12" P2_N \
    "vmulps %%ymm15, %%ymm12, %%ymm12" P2_N \
    "vextractf128 $1, %%ymm12, %%xmm13" P2_N \
    P2_STORE(t0,12) P2_STORE(t1,13)
#define P2_LOOP_END \
    "addq $34, %[g]" P2_N "addq $34, %[u]" P2_N \
    "addq $256, %[qoff]" P2_N "decl %k[nb]" P2_N "jnz 1b" P2_N \
    "movl $0x39000000, %%eax" P2_N \
    "vmovd %%eax, %%xmm15" P2_N "vbroadcastss %%xmm15, %%ymm15" P2_N
#define P2_BODY(T) T(P2_ZERO) "1:" P2_N \
    P2_WEIGHTS0 T(P2_STAGE0) P2_WEIGHTS(8) T(P2_STAGE1) \
    P2_WEIGHTS(16) T(P2_STAGE2) P2_WEIGHTS_LAST T(P2_STAGE3) \
    P2_SCALE(15) T(P2_FMA) P2_LOOP_END T(P2_END)
#define P2_BODY6 P2_T6(P2_ZERO) "1:" P2_N P2_SCALE(15) \
    "vmovq %%xmm15, %%r10" P2_N \
    P2_WEIGHTS0 P2_PACK(0) P2_WEIGHTS(8) P2_JOIN(1) \
    P2_DX8 P2_PAIR_FMA(0,1,6,0,0) P2_PAIR_FMA(2,3,7,1,0) P2_PAIR_FMA(4,5,15,2,0) \
    P2_WEIGHTS(16) P2_PACK(2) P2_WEIGHTS_LAST P2_JOIN(3) \
    P2_DX8 P2_PAIR_FMA(0,1,6,3,2) P2_PAIR_FMA(2,3,7,4,2) P2_PAIR_FMA(4,5,15,5,2) \
    P2_LOOP_END P2_END_PAIR(0,1,0,3) P2_END_PAIR(2,3,1,4) P2_END_PAIR(4,5,2,5)
#define P2_ASM(body) asm volatile(body \
    : [g] "+&r"(g), [u] "+&r"(u), [qoff] "+&r"(qoff), [nb] "+&r"(nb) \
    : [tab] "r"(table), [act] "r"(a), [out] "r"(out), \
      [row] "r"((size_t)r), [ds] "i"(offsetof(TqAct,d)) \
    : "rax", "rcx", "rdx", "r10", "r11", "cc", "memory", \
      "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", \
      "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15")

template<int NT>
__attribute__((target("avxvnni"), noinline))
void down_pair_tile(const int16_t* table, const uint8_t* w,
             size_t row_bytes, int n, const TqAct* const* a,
             float* const* out, int r0, int r1) {
    static_assert(NT == 1 || NT == 2 || NT == 3 || NT == 4 || NT == 6);
    static_assert(offsetof(TqAct,q) == 0);
    for (int r=r0; r+1<r1; r+=2) {
        const uint8_t* g=w+(size_t)r*row_bytes;
        const uint8_t* u=g+row_bytes;
        size_t qoff=0;
        int nb=n/128;
        if constexpr(NT==1) { P2_ASM(P2_BODY(P2_T1)); }
        if constexpr(NT==2) { P2_ASM(P2_BODY(P2_T2)); }
        if constexpr(NT==3) { P2_ASM(P2_BODY(P2_T3)); }
        if constexpr(NT==4) { P2_ASM(P2_BODY(P2_T4)); }
        if constexpr(NT==6) { P2_ASM(P2_BODY6); }
    }
}
#undef P2_ASM
#undef P2_BODY6
#undef P2_BODY
#undef P2_LOOP_END
#undef P2_END
#undef P2_STORE
#undef P2_END_PAIR
#undef P2_DX8
#undef P2_PAIR_FMA
#undef P2_JOIN
#undef P2_PACK
#undef P2_JOIN_O
#undef P2_JOIN_E
#undef P2_PACK_O
#undef P2_PACK_E
#undef P2_PAIR_SUM
#undef P2_PAIR_SUM_TO
#undef P2_ZERO
#undef P2_T6
#undef P2_T4
#undef P2_T3
#undef P2_T2
#undef P2_T1
#undef P2_FMA
#undef P2_FMA_AT
#undef P2_SCALE
#undef P2_STAGE3
#undef P2_STAGE2
#undef P2_STAGE1
#undef P2_STAGE0
#undef P2_DOT
#undef P2_DOT_TO
#undef P2_WEIGHTS
#undef P2_WEIGHTS0
#undef P2_WEIGHT
#undef P2_WEIGHT0
#undef P2_LUT
#undef P2_WEIGHT_LAST
#undef P2_WEIGHTS_LAST
#undef P2_FROM_WIN
#undef P2_NEXT
#undef P2_INDEX
#undef P2_WIN_LAST
#undef P2_WIN
#undef P2_WIN0
#undef P2_N
#undef P2_X
#undef P2_Y
#undef P2_STR
#undef P2_STR_
