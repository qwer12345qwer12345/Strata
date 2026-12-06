// Included inside iq4's x86 namespace, before IQ4_DOT and IQ4_FIN are undefined.
// Twelve XMM accumulators: six per row. Four scratch YMMs, one decoded
// 32-weight group reused by all six tokens. Rotate the four FP32 chains
// after each scalar FMA; four rotations restore their original lane order.
#define IQ6_ZERO(A) "vxorps %%xmm" A ", %%xmm" A ", %%xmm" A "\n\t"
#define IQ6_DECODE(P,O,H) \
    "vmovdqa " O "(" P "), %%ymm12\n\t" \
    ".if " H "\n\t" "vpsrlw $4, %%ymm12, %%ymm12\n\t" ".endif\n\t" \
    "vpand %[mask], %%ymm12, %%ymm12\n\t" \
    "vmovdqa %[table], %%ymm13\n\t" \
    "vpshufb %%ymm12, %%ymm13, %%ymm12\n\t"
#define IQ6_TOKEN(Q,D,C,SC,A) \
    "movq " Q "(%[act]), %%rax\n\t" IQ4_DOT("12","13","0") \
    "vextracti128 $1, %%ymm13, %%xmm14\n\t" \
    "vpaddd %%xmm14, %%xmm13, %%xmm13\n\t" \
    "vphaddd %%xmm13, %%xmm13, %%xmm13\n\t" \
    "vphaddd %%xmm13, %%xmm13, %%xmm13\n\t" \
    "movq " C "(%[act]), %%rax\n\t" \
    "vmovd (%%rax,%%r9), %%xmm14\n\t" \
    "vpsubd %%xmm14, %%xmm13, %%xmm13\n\t" \
    "vcvtdq2ps %%xmm13, %%xmm13\n\t" \
    "vpxor %%xmm14, %%xmm14, %%xmm14\n\t" \
    "vpinsrw $0, (" SC "), %%xmm14, %%xmm14\n\t" \
    "vcvtph2ps %%xmm14, %%xmm14\n\t" \
    "movq " D "(%[act]), %%rax\n\t" \
    "vmulss (%%rax,%%r9), %%xmm14, %%xmm14\n\t" \
    "vfmadd231ss %%xmm14, %%xmm13, %%xmm" A "\n\t" \
    "vshufps $0x39, %%xmm" A ", %%xmm" A ", %%xmm" A "\n\t"
#define IQ6_TOKENS(S,A,B,C,D,E,F) \
    IQ6_TOKEN("0","8","16",S,A) IQ6_TOKEN("24","32","40",S,B) \
    IQ6_TOKEN("48","56","64",S,C) IQ6_TOKEN("72","80","88",S,D) \
    IQ6_TOKEN("96","104","112",S,E) IQ6_TOKEN("120","128","136",S,F)
#define IQ6_GROUP(O,H) \
    IQ6_DECODE("%[gq]",O,H) IQ6_TOKENS("%[gs]","0","1","2","3","4","5") \
    ".if %c[two]\n\t" \
    IQ6_DECODE("%[uq]",O,H) IQ6_TOKENS("%[us]","6","7","8","9","10","11") \
    ".endif\n\t" \
    "addq $32, %%r8\n\t" "addq $4, %%r9\n\t"
template<bool V,bool Two=true> AVX2 __attribute__((noinline)) void pair_row6(Matrix g,Matrix u,int r,int ur,const ActView* a,float* gg,float* uu){
    static_assert(sizeof(ActView)==24 && offsetof(ActView,d)==8 && offsetof(ActView,correction)==16);
    alignas(32) static constexpr auto table=[](){std::array<uint8_t,32> v{};for(int j=0;j<32;++j)v[j]=uint8_t((code[j%16]+128)/(V?1:2));return v;}();
    alignas(32) static constexpr auto mask=[](){std::array<uint8_t,32> v{};for(auto& x:v)x=15;return v;}();
    alignas(32) static constexpr auto ones=[](){std::array<int16_t,16> v{};for(auto& x:v)x=1;return v;}();
    int nb=g.n/128;size_t go=size_t(r)*nb,uo=size_t(ur)*nb;
    const Block* gq=g.q+go;const Block* uq=u.q+uo;
    const uint16_t* gs=g.scale+go;const uint16_t* us=u.scale+uo;
    asm volatile(
        IQ6_ZERO("0") IQ6_ZERO("1") IQ6_ZERO("2") IQ6_ZERO("3") IQ6_ZERO("4") IQ6_ZERO("5")
        ".if %c[two]\n\t" IQ6_ZERO("6") IQ6_ZERO("7") IQ6_ZERO("8") IQ6_ZERO("9") IQ6_ZERO("10") IQ6_ZERO("11") ".endif\n\t"
        "xorq %%r8, %%r8\n\t" "xorq %%r9, %%r9\n\t" "1:\n\t"
        IQ6_GROUP("0","0") IQ6_GROUP("0","1") IQ6_GROUP("32","0") IQ6_GROUP("32","1")
        "addq $64, %[gq]\n\t" "addq $64, %[uq]\n\t" "addq $2, %[gs]\n\t" "addq $2, %[us]\n\t"
        "decl %[nb]\n\t" "jnz 1b\n\t"
        IQ4_FIN("0","%[gg]","0") IQ4_FIN("1","%[gg]","4") IQ4_FIN("2","%[gg]","8")
        IQ4_FIN("3","%[gg]","12") IQ4_FIN("4","%[gg]","16") IQ4_FIN("5","%[gg]","20")
        ".if %c[two]\n\t" IQ4_FIN("6","%[uu]","0") IQ4_FIN("7","%[uu]","4") IQ4_FIN("8","%[uu]","8")
        IQ4_FIN("9","%[uu]","12") IQ4_FIN("10","%[uu]","16") IQ4_FIN("11","%[uu]","20") ".endif\n\t"
        "vzeroupper\n\t"
        :[gq]"+&r"(gq),[uq]"+&r"(uq),[gs]"+&r"(gs),[us]"+&r"(us),[nb]"+&r"(nb)
        :[act]"r"(a),[gg]"r"(gg),[uu]"r"(uu),[two]"i"(Two?1:0),[vnni]"i"(V?1:0),[table]"m"(table),[mask]"m"(mask),[ones]"m"(ones)
        :"rax","r8","r9","cc","memory","ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
         "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15");
}
#undef IQ6_ZERO
#undef IQ6_DECODE
#undef IQ6_TOKEN
#undef IQ6_TOKENS
#undef IQ6_GROUP
