// Fixed 640-wide / 170-byte-stride TQ2_T Down tiles.
// Single-pass VEX; all vector temporaries explicitly coloured.
#define N5_STR_(x) #x
#define N5_STR(x) N5_STR_(x)
#define N5_Y(r) "%%ymm" N5_STR(r)
#define N5_X(r) "%%xmm" N5_STR(r)
#define N5_N "\n\t"
// Extract four overlapping states from a single 5-byte window, in reverse
// order.  The first and last windows use only in-block loads (wrap at 0).
#define N5_WIN0(b) \
    "movl 2(%[" #b "]), %%eax" N5_N "bswap %%eax" N5_N \
    "movzbl 33(%[" #b "]), %%r11d" N5_N "shlq $32, %%r11" N5_N \
    "orq %%rax, %%r11" N5_N
#define N5_WIN(b,k) \
    "movq " N5_STR(k) "+1(%[" #b "]), %%r11" N5_N \
    "bswap %%r11" N5_N "shrq $24, %%r11" N5_N
#define N5_WIN_LAST(b) "movq 26(%[" #b "]), %%r11" N5_N "bswap %%r11" N5_N
#define N5_INDEX "movl %%r11d, %%eax" N5_N "andl $32767, %%eax" N5_N
#define N5_NEXT "shrq $8, %%r11" N5_N N5_INDEX
#define N5_LUT(w,mask) \
    "vpbroadcastq (%[tab],%%rax,8), %%ymm12" N5_N \
    "vpblendd $" N5_STR(mask) ", %%ymm12, " N5_Y(w) ", " N5_Y(w) N5_N
#define N5_FROM_WIN(w) N5_INDEX \
    "vpbroadcastq (%[tab],%%rax,8), " N5_Y(w) N5_N \
    N5_NEXT N5_LUT(w,48) N5_NEXT N5_LUT(w,12) N5_NEXT N5_LUT(w,3)
#define N5_WEIGHT0(b,w) N5_WIN0(b) N5_FROM_WIN(w)
#define N5_WEIGHT(b,k,w) N5_WIN(b,k) N5_FROM_WIN(w)
#define N5_WEIGHT_LAST(b,w) N5_WIN_LAST(b) N5_FROM_WIN(w)
#define N5_WEIGHTS0 \
    N5_WEIGHT0(g,8) N5_WEIGHT(g,4,9) \
    N5_WEIGHT0(u,10) N5_WEIGHT(u,4,11)
#define N5_WEIGHTS(k) \
    N5_WEIGHT(g,k,8) N5_WEIGHT(g,k+4,9) \
    N5_WEIGHT(u,k,10) N5_WEIGHT(u,k+4,11)
#define N5_WEIGHTS_LAST \
    N5_WEIGHT(g,24,8) N5_WEIGHT_LAST(g,9) \
    N5_WEIGHT(u,24,10) N5_WEIGHT_LAST(u,11)
#define N5_DOT_TO(t,k,d) \
    "movq " N5_STR(t) "*8(%[act]), %%rcx" N5_N \
    "vmovdqa " N5_STR(k) "*64(%%rcx,%[qoff]), %%ymm12" N5_N \
    "vpmaddwd %%ymm8, %%ymm12, %%ymm13" N5_N \
    "vpmaddwd %%ymm10, %%ymm12, %%ymm12" N5_N \
    "vmovdqa " N5_STR(k) "*64+32(%%rcx,%[qoff]), %%ymm14" N5_N \
    "%{vex%} vpdpwssd %%ymm9, %%ymm14, %%ymm13" N5_N \
    "%{vex%} vpdpwssd %%ymm11, %%ymm14, %%ymm12" N5_N \
    "vpunpckldq %%ymm12, %%ymm13, %%ymm14" N5_N \
    "vpunpckhdq %%ymm12, %%ymm13, %%ymm13" N5_N \
    "vpaddd %%ymm14, %%ymm13, %%ymm13" N5_N \
    "vextracti128 $1, %%ymm13, %%xmm14" N5_N \
    "vpaddd %%xmm14, %%xmm13, " N5_X(d) N5_N
#define N5_DOT(t,k) N5_DOT_TO(t,k,13)
// The dot result is [R0_even,R1_even,R0_odd,R1_odd] in XMM13. The
// two qword halves hold disjoint exact integer partial sums. Pair two
// groups with unpack-low/high and vertical add, producing [R0g0,R1g0,R0g1,R1g1].
#define N5_PAIR_SUM_TO(prev,d) \
    "vpunpcklqdq %%xmm13, " N5_X(prev) ", %%xmm12" N5_N \
    "vpunpckhqdq %%xmm13, " N5_X(prev) ", %%xmm13" N5_N \
    "vpaddd %%xmm12, %%xmm13, " N5_X(d) N5_N
#define N5_PAIR_SUM(prev) N5_PAIR_SUM_TO(prev,13)
// For 1..4 tokens, stage exact integer pairs in YMM4..7, then one FMA
// per token per 128-weight block. No integer staging stores.
#define N5_STAGE0(t,s) N5_DOT_TO(t,0,s)
#define N5_STAGE1(t,s) N5_DOT(t,1) N5_PAIR_SUM_TO(s,s)
#define N5_STAGE2(t,s) N5_DOT(t,2) "vinserti128 $1, %%xmm13, " N5_Y(s) ", " N5_Y(s) N5_N
#define N5_STAGE3(t,s) N5_DOT(t,3) \
    "vextracti128 $1, " N5_Y(s) ", %%xmm14" N5_N \
    N5_PAIR_SUM(14) \
    "vinserti128 $1, %%xmm13, " N5_Y(s) ", " N5_Y(s) N5_N
#define N5_SCALE(w) \
    "movzwl (%[g]), %%eax" N5_N \
    "movzwl (%[u]), %%edx" N5_N \
    "shll $16, %%edx" N5_N \
    "orl %%edx, %%eax" N5_N \
    "vmovd %%eax, %%xmm15" N5_N \
    "vpbroadcastd %%xmm15, %%xmm15" N5_N \
    "vcvtph2ps %%xmm15, " N5_Y(w) N5_N \
    "movq %[qoff], %%rdx" N5_N \
    "shrq $4, %%rdx" N5_N
#define N5_FMA_AT(t,s,w) \
    "movq " N5_STR(t) "*8(%[act]), %%rcx" N5_N \
    "vmovups %c[ds](%%rcx,%%rdx), %%xmm12" N5_N \
    "vunpcklps %%xmm12, %%xmm12, %%xmm13" N5_N \
    "vunpckhps %%xmm12, %%xmm12, %%xmm12" N5_N \
    "vinsertf128 $1, %%xmm12, %%ymm13, %%ymm13" N5_N \
    "vmulps " N5_Y(w) ", %%ymm13, %%ymm13" N5_N \
    "vcvtdq2ps " N5_Y(s) ", " N5_Y(s) N5_N \
    "vfmadd231ps %%ymm13, " N5_Y(s) ", " N5_Y(t) N5_N
#define N5_FMA(t,s) N5_FMA_AT(t,s,15)
// At six tokens, two tokens share a YMM, separately for groups 0/1
// and 2/3. Six FP accumulators and three integer staging vectors suffice.
// Each dot reduces across lanes into two partial pairs. Pair adjacent
// groups with XMM unpack/vertical add, preserving the packed FP layout.
#define N5_PACK_E(t,s,k) N5_DOT_TO(t,k,s)
#define N5_PACK_O(t,s,k) N5_DOT(t,k) \
    "vinserti128 $1, %%xmm13, " N5_Y(s) ", " N5_Y(s) N5_N
#define N5_JOIN_E(t,s,k) N5_DOT(t,k) N5_PAIR_SUM(s) \
    "vinserti128 $0, %%xmm13, " N5_Y(s) ", " N5_Y(s) N5_N
#define N5_JOIN_O(t,s,k) N5_DOT(t,k) \
    "vextracti128 $1, " N5_Y(s) ", %%xmm14" N5_N \
    N5_PAIR_SUM(14) \
    "vinserti128 $1, %%xmm13, " N5_Y(s) ", " N5_Y(s) N5_N
#define N5_PACK(k) \
    N5_PACK_E(0,6,k) N5_PACK_O(1,6,k) \
    N5_PACK_E(2,7,k) N5_PACK_O(3,7,k) \
    N5_PACK_E(4,15,k) N5_PACK_O(5,15,k)
#define N5_JOIN(k) \
    N5_JOIN_E(0,6,k) N5_JOIN_O(1,6,k) \
    N5_JOIN_E(2,7,k) N5_JOIN_O(3,7,k) \
    N5_JOIN_E(4,15,k) N5_JOIN_O(5,15,k)
#define N5_PAIR_FMA(t0,t1,s,acc,k) \
    "movq " N5_STR(t0) "*8(%[act]), %%rcx" N5_N \
    "vmovq %c[ds]+" N5_STR(k) "*4(%%rcx,%%rdx), %%xmm12" N5_N \
    "vunpcklps %%xmm12, %%xmm12, %%xmm12" N5_N \
    "movq " N5_STR(t1) "*8(%[act]), %%rcx" N5_N \
    "vmovq %c[ds]+" N5_STR(k) "*4(%%rcx,%%rdx), %%xmm13" N5_N \
    "vunpcklps %%xmm13, %%xmm13, %%xmm13" N5_N \
    "vinsertf128 $1, %%xmm13, %%ymm12, %%ymm12" N5_N \
    "vmulps %%ymm8, %%ymm12, %%ymm12" N5_N \
    "vcvtdq2ps " N5_Y(s) ", " N5_Y(s) N5_N \
    "vfmadd231ps %%ymm12, " N5_Y(s) ", " N5_Y(acc) N5_N
#define N5_DX8 "vmovq %%r10, %%xmm8" N5_N "vpbroadcastq %%xmm8, %%ymm8" N5_N
#define N5_T1(m) m(0,4)
#define N5_T2(m) N5_T1(m) m(1,5)
#define N5_T3(m) N5_T2(m) m(2,6)
#define N5_T4(m) N5_T3(m) m(3,7)
#define N5_T6(m) m(0,0) m(1,0) m(2,0) m(3,0) m(4,0) m(5,0)
#define N5_ZERO(t,s) "vxorps " N5_Y(t) ", " N5_Y(t) ", " N5_Y(t) N5_N
#define N5_END(t,s) \
    "vextractf128 $1, " N5_Y(t) ", %%xmm13" N5_N \
    "vmovhlps " N5_X(t) ", " N5_X(t) ", %%xmm12" N5_N \
    "vaddps %%xmm12, " N5_X(t) ", %%xmm12" N5_N \
    "vmovhlps %%xmm13, %%xmm13, %%xmm14" N5_N \
    "vaddps %%xmm14, %%xmm13, %%xmm13" N5_N \
    "vaddps %%xmm13, %%xmm12, %%xmm12" N5_N \
    "vmulps %%xmm15, %%xmm12, %%xmm12" N5_N \
    "movq " N5_STR(t) "*8(%[out]), %%rcx" N5_N \
    "vmovq %%xmm12, (%%rcx,%[row],4)" N5_N
#define N5_STORE(t,x) \
    "movq " N5_STR(t) "*8(%[out]), %%rcx" N5_N \
    "vmovq " N5_X(x) ", (%%rcx,%[row],4)" N5_N
#define N5_END_PAIR(t0,t1,a0,a1) \
    "vpermilps $78, " N5_Y(a0) ", %%ymm12" N5_N \
    "vaddps %%ymm12, " N5_Y(a0) ", %%ymm12" N5_N \
    "vpermilps $78, " N5_Y(a1) ", %%ymm13" N5_N \
    "vaddps %%ymm13, " N5_Y(a1) ", %%ymm13" N5_N \
    "vaddps %%ymm13, %%ymm12, %%ymm12" N5_N \
    "vmulps %%ymm15, %%ymm12, %%ymm12" N5_N \
    "vextractf128 $1, %%ymm12, %%xmm13" N5_N \
    N5_STORE(t0,12) N5_STORE(t1,13)
// Five independent sequential block updates, no inner backedge. The next
// pair pointer selects the current pair on the last iteration: hints always
// address valid compressed bytes, even at an odd tail. No extra LUT reads.
#define N5_ADV "addq $34, %[g]" N5_N "addq $34, %[u]" N5_N "addq $256, %[qoff]" N5_N
#define N5_HINT "leaq 204(%[g]), %%rax" N5_N "leaq -136(%[g]), %%r11" N5_N \
    "cmpl $4, %k[left]" N5_N "cmovl %%r11, %%rax" N5_N \
    "prefetcht0 0(%%rax)" N5_N "prefetcht0 33(%%rax)" N5_N \
    "prefetcht0 170(%%rax)" N5_N "prefetcht0 203(%%rax)" N5_N
#define N5_NOHINT ""
#define N5_FINISH "movl $0x39000000, %%eax" N5_N \
    "vmovd %%eax, %%xmm15" N5_N "vbroadcastss %%xmm15, %%ymm15" N5_N
#define N5_BLOCK(T,H) N5_WEIGHTS0 T(N5_STAGE0) N5_WEIGHTS(8) T(N5_STAGE1) \
    N5_WEIGHTS(16) T(N5_STAGE2) N5_WEIGHTS_LAST T(N5_STAGE3) \
    H N5_SCALE(15) T(N5_FMA)
#define N5_BLOCK6(H) N5_SCALE(15) "vmovq %%xmm15, %%r10" N5_N \
    N5_WEIGHTS0 N5_PACK(0) N5_WEIGHTS(8) N5_JOIN(1) \
    N5_DX8 N5_PAIR_FMA(0,1,6,0,0) N5_PAIR_FMA(2,3,7,1,0) N5_PAIR_FMA(4,5,15,2,0) \
    N5_WEIGHTS(16) N5_PACK(2) N5_WEIGHTS_LAST N5_JOIN(3) H \
    N5_DX8 N5_PAIR_FMA(0,1,6,3,2) N5_PAIR_FMA(2,3,7,4,2) N5_PAIR_FMA(4,5,15,5,2)
#define N5_BODY(T) T(N5_ZERO) \
    N5_BLOCK(T,N5_NOHINT) N5_ADV N5_BLOCK(T,N5_NOHINT) N5_ADV \
    N5_BLOCK(T,N5_NOHINT) N5_ADV N5_BLOCK(T,N5_NOHINT) N5_ADV \
    N5_BLOCK(T,N5_HINT) N5_FINISH T(N5_END)
#define N5_BODY6 N5_T6(N5_ZERO) \
    N5_BLOCK6(N5_NOHINT) N5_ADV N5_BLOCK6(N5_NOHINT) N5_ADV \
    N5_BLOCK6(N5_NOHINT) N5_ADV N5_BLOCK6(N5_NOHINT) N5_ADV \
    N5_BLOCK6(N5_HINT) N5_FINISH N5_END_PAIR(0,1,0,3) N5_END_PAIR(2,3,1,4) N5_END_PAIR(4,5,2,5)
#define N5_CLOBBER "rax", "rcx", "rdx", "r10", "r11", "cc", "memory", \
    "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", \
    "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15"
#define N5_ASM(body) asm volatile(body \
    : [g] "+&r"(g), [u] "+&r"(u), [qoff] "+&r"(qoff) \
    : [tab] "r"(table), [act] "r"(a), [out] "r"(out), [left] "r"(r1-r), \
      [row] "r"((size_t)r), [ds] "i"(offsetof(TqAct,d)) : N5_CLOBBER)

template<int NT>
__attribute__((target("avxvnni"), noinline))
void down_nb5_pair(const int16_t* table, const uint8_t* w,
                   const TqAct* const* a, float* const* out, int r0, int r1) {
    static_assert(NT==3 || NT==4 || NT==6);
    static_assert(offsetof(TqAct,q)==0);
    for (int r=r0; r+1<r1; r+=2) {
        const uint8_t* g=w+(size_t)r*170;
        const uint8_t* u=g+170;
        size_t qoff=0;
        if constexpr(NT==3) { N5_ASM(N5_BODY(N5_T3)); }
        if constexpr(NT==4) { N5_ASM(N5_BODY(N5_T4)); }
        if constexpr(NT==6) { N5_ASM(N5_BODY6); }
    }
}

// Four rows, group-major accumulator layout. YMM0..3 hold the four
// independent FMA chains, lanes [r0t0,r0t1,r1t0,r1t1,r2t0,r2t1,r3t0,r3t1].
// NT=1 uses the low XMM lanes [r0,r1,r2,r3]. Each group retains
// the two activation vectors per token while visiting four rows.
// Register 14 holds the four row scales (duplicated for NT=2).
#define N5_QWIN0(k) "movl " N5_STR(k) "+2(%[g]), %%eax" N5_N "bswap %%eax" N5_N \
    "movzbl " N5_STR(k) "+33(%[g]), %%r11d" N5_N "shlq $32, %%r11" N5_N "orq %%rax, %%r11" N5_N
#define N5_QWIN(k) "movq " N5_STR(k) "+1(%[g]), %%r11" N5_N "bswap %%r11" N5_N "shrq $24, %%r11" N5_N
#define N5_QLAST(k) "movq " N5_STR(k) "+26(%[g]), %%r11" N5_N "bswap %%r11" N5_N
#define N5_QW0(r) N5_QWIN0(r) N5_FROM_WIN(8) N5_QWIN(r+4) N5_FROM_WIN(9)
#define N5_QW1(r) N5_QWIN(r+8) N5_FROM_WIN(8) N5_QWIN(r+12) N5_FROM_WIN(9)
#define N5_QW2(r) N5_QWIN(r+16) N5_FROM_WIN(8) N5_QWIN(r+20) N5_FROM_WIN(9)
#define N5_QW3(r) N5_QWIN(r+24) N5_FROM_WIN(8) N5_QLAST(r) N5_FROM_WIN(9)
#define N5_QLOAD1(k) "vmovdqa " N5_STR(k) "*64(%[a0],%[qoff]), %%ymm4" N5_N \
    "vmovdqa " N5_STR(k) "*64+32(%[a0],%[qoff]), %%ymm5" N5_N
#define N5_QLOAD2(k) N5_QLOAD1(k) "vmovdqa " N5_STR(k) "*64(%[a1],%[qoff]), %%ymm6" N5_N \
    "vmovdqa " N5_STR(k) "*64+32(%[a1],%[qoff]), %%ymm7" N5_N
// Four exact dot vectors are transposed/reduced together. QRED's output
// is one XMM holding the sums in the original order of its four inputs.
#define N5_QRED(a,b,c,d,tmp) \
    "vpunpckldq " N5_Y(b) ", " N5_Y(a) ", " N5_Y(tmp) N5_N \
    "vpunpckhdq " N5_Y(b) ", " N5_Y(a) ", " N5_Y(a) N5_N \
    "vpaddd " N5_Y(tmp) ", " N5_Y(a) ", " N5_Y(a) N5_N \
    "vpunpckldq " N5_Y(d) ", " N5_Y(c) ", " N5_Y(tmp) N5_N \
    "vpunpckhdq " N5_Y(d) ", " N5_Y(c) ", " N5_Y(c) N5_N \
    "vpaddd " N5_Y(tmp) ", " N5_Y(c) ", " N5_Y(c) N5_N \
    "vpunpcklqdq " N5_Y(c) ", " N5_Y(a) ", " N5_Y(tmp) N5_N \
    "vpunpckhqdq " N5_Y(c) ", " N5_Y(a) ", " N5_Y(a) N5_N \
    "vpaddd " N5_Y(tmp) ", " N5_Y(a) ", " N5_Y(a) N5_N \
    "vextracti128 $1, " N5_Y(a) ", " N5_X(tmp) N5_N \
    "vpaddd " N5_X(tmp) ", " N5_X(a) ", " N5_X(a) N5_N
#define N5_QDOT1(p) "vpmaddwd %%ymm8, %%ymm4, " N5_Y(p) N5_N \
    "%{vex%} vpdpwssd %%ymm9, %%ymm5, " N5_Y(p) N5_N
#define N5_QPACK1(W) W(0) N5_QDOT1(6) W(170) N5_QDOT1(7) \
    W(340) N5_QDOT1(10) W(510) N5_QDOT1(11) N5_QRED(6,7,10,11,12) \
    "vmovdqa %%xmm6, %%xmm13" N5_N
#define N5_QDOT2A "vpmaddwd %%ymm8, %%ymm4, %%ymm10" N5_N \
    "vpmaddwd %%ymm8, %%ymm6, %%ymm11" N5_N \
    "%{vex%} vpdpwssd %%ymm9, %%ymm5, %%ymm10" N5_N \
    "%{vex%} vpdpwssd %%ymm9, %%ymm7, %%ymm11" N5_N
#define N5_QDOT2B "vpmaddwd %%ymm8, %%ymm4, %%ymm12" N5_N \
    "vpmaddwd %%ymm8, %%ymm6, %%ymm8" N5_N \
    "%{vex%} vpdpwssd %%ymm9, %%ymm5, %%ymm12" N5_N \
    "%{vex%} vpdpwssd %%ymm9, %%ymm7, %%ymm8" N5_N
#define N5_QPACK2(W) W(0) N5_QDOT2A W(170) N5_QDOT2B N5_QRED(10,11,12,8,9) \
    "vmovdqa %%xmm10, %%xmm13" N5_N \
    W(340) N5_QDOT2A W(510) N5_QDOT2B N5_QRED(10,11,12,8,9) \
    "vinserti128 $1, %%xmm10, %%ymm13, %%ymm13" N5_N
#define N5_QHALF "vpxor %%xmm14, %%xmm14, %%xmm14" N5_N \
    "vpinsrw $0, 0(%[g]), %%xmm14, %%xmm14" N5_N "vpinsrw $1, 170(%[g]), %%xmm14, %%xmm14" N5_N \
    "vpinsrw $2, 340(%[g]), %%xmm14, %%xmm14" N5_N "vpinsrw $3, 510(%[g]), %%xmm14, %%xmm14" N5_N
#define N5_QOFF "movq %[qoff], %%rdx" N5_N "shrq $4, %%rdx" N5_N
#define N5_QSCALE1 N5_QHALF "vcvtph2ps %%xmm14, %%xmm14" N5_N N5_QOFF
#define N5_QSCALE2 N5_QHALF "vpunpcklwd %%xmm14, %%xmm14, %%xmm14" N5_N \
    "vcvtph2ps %%xmm14, %%ymm14" N5_N N5_QOFF
#define N5_QFMA1(k) "vbroadcastss %c[ds]+" N5_STR(k) "*4(%[a0],%%rdx), %%xmm12" N5_N \
    "vmulps %%xmm14, %%xmm12, %%xmm12" N5_N "vcvtdq2ps %%xmm13, %%xmm13" N5_N \
    "vfmadd231ps %%xmm12, %%xmm13, " N5_X(k) N5_N
#define N5_QFMA2(k) "vbroadcastss %c[ds]+" N5_STR(k) "*4(%[a0],%%rdx), %%ymm12" N5_N \
    "vbroadcastss %c[ds]+" N5_STR(k) "*4(%[a1],%%rdx), %%ymm15" N5_N \
    "vpblendd $170, %%ymm15, %%ymm12, %%ymm12" N5_N \
    "vmulps %%ymm14, %%ymm12, %%ymm12" N5_N \
    "vcvtdq2ps %%ymm13, %%ymm13" N5_N "vfmadd231ps %%ymm12, %%ymm13, " N5_Y(k) N5_N
#define N5_QGROUP(k,W,L,P,F) L(k) P(W) F(k)
#define N5_QBODY(L,P,F,S) N5_T4(N5_ZERO) "1:" N5_N S \
    N5_QGROUP(0,N5_QW0,L,P,F) N5_QGROUP(1,N5_QW1,L,P,F) \
    N5_QGROUP(2,N5_QW2,L,P,F) N5_QGROUP(3,N5_QW3,L,P,F) \
    "addq $34, %[g]" N5_N "addq $256, %[qoff]" N5_N "decl %k[nb]" N5_N "jnz 1b" N5_N \
    "vaddps %%ymm1, %%ymm0, %%ymm0" N5_N "vaddps %%ymm3, %%ymm2, %%ymm2" N5_N \
    "vaddps %%ymm2, %%ymm0, %%ymm0" N5_N N5_FINISH "vmulps %%ymm15, %%ymm0, %%ymm0" N5_N
#define N5_QEND1 "vmovups %%xmm0, (%[o0])" N5_N
#define N5_QEND2 "vextractf128 $1, %%ymm0, %%xmm13" N5_N \
    "vshufps $136, %%xmm13, %%xmm0, %%xmm12" N5_N "vmovups %%xmm12, (%[o0])" N5_N \
    "vshufps $221, %%xmm13, %%xmm0, %%xmm12" N5_N "vmovups %%xmm12, (%[o1])" N5_N
#define N5_QASM(body) asm volatile(body \
    : [g] "+&r"(g), [qoff] "+&r"(qoff), [nb] "+&r"(nb) \
    : [tab] "r"(table), [a0] "r"(a[0]), [a1] "r"(a[NT-1]), \
      [o0] "r"(out[0]+r), [o1] "r"(out[NT-1]+r), [ds] "i"(offsetof(TqAct,d)) : N5_CLOBBER)

template<int NT>
__attribute__((target("avxvnni"), noinline))
void down_nb5_quad(const int16_t* table, const uint8_t* w,
                   const TqAct* const* a, float* const* out, int r0, int r1) {
    static_assert(NT==1 || NT==2);
    static_assert(offsetof(TqAct,q)==0);
    for(int r=r0; r1-r>=4; r+=4) {
        const uint8_t* g=w+(size_t)r*170;
        size_t qoff=0;
        int nb=5;
        if constexpr(NT==1) { N5_QASM(N5_QBODY(N5_QLOAD1,N5_QPACK1,N5_QFMA1,N5_QSCALE1) N5_QEND1); }
        if constexpr(NT==2) { N5_QASM(N5_QBODY(N5_QLOAD2,N5_QPACK2,N5_QFMA2,N5_QSCALE2) N5_QEND2); }
    }
}

#undef N5_QASM
#undef N5_QEND2
#undef N5_QEND1
#undef N5_QBODY
#undef N5_QGROUP
#undef N5_QFMA2
#undef N5_QFMA1
#undef N5_QSCALE2
#undef N5_QSCALE1
#undef N5_QOFF
#undef N5_QHALF
#undef N5_QPACK2
#undef N5_QDOT2B
#undef N5_QDOT2A
#undef N5_QPACK1
#undef N5_QDOT1
#undef N5_QRED
#undef N5_QLOAD2
#undef N5_QLOAD1
#undef N5_QW3
#undef N5_QW2
#undef N5_QW1
#undef N5_QW0
#undef N5_QLAST
#undef N5_QWIN
#undef N5_QWIN0
#undef N5_ASM
#undef N5_CLOBBER
#undef N5_BODY6
#undef N5_BODY
#undef N5_BLOCK6
#undef N5_BLOCK
#undef N5_FINISH
#undef N5_NOHINT
#undef N5_HINT
#undef N5_ADV
#undef N5_END_PAIR
#undef N5_STORE
#undef N5_END
#undef N5_ZERO
#undef N5_T6
#undef N5_T4
#undef N5_T3
#undef N5_T2
#undef N5_T1
#undef N5_DX8
#undef N5_PAIR_FMA
#undef N5_JOIN
#undef N5_PACK
#undef N5_JOIN_O
#undef N5_JOIN_E
#undef N5_PACK_O
#undef N5_PACK_E
#undef N5_FMA
#undef N5_FMA_AT
#undef N5_SCALE
#undef N5_STAGE3
#undef N5_STAGE2
#undef N5_STAGE1
#undef N5_STAGE0
#undef N5_PAIR_SUM
#undef N5_PAIR_SUM_TO
#undef N5_DOT
#undef N5_DOT_TO
#undef N5_WEIGHTS_LAST
#undef N5_WEIGHTS
#undef N5_WEIGHTS0
#undef N5_WEIGHT_LAST
#undef N5_WEIGHT
#undef N5_WEIGHT0
#undef N5_FROM_WIN
#undef N5_LUT
#undef N5_NEXT
#undef N5_INDEX
#undef N5_WIN_LAST
#undef N5_WIN
#undef N5_WIN0
#undef N5_N
#undef N5_X
#undef N5_Y
#undef N5_STR
#undef N5_STR_
