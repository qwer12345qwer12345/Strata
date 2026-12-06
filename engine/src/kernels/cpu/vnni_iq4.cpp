#include "vnni_iq4.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#include <immintrin.h>
#define IQ4_X86 1
#endif
namespace strata::kernels::cpu::iq4 {
float half_to_float(uint16_t h) noexcept {
    const int e=(h>>10)&31, m=h&1023;
    float f=e==31?(m?NAN:INFINITY):std::ldexp(float(e?1024+m:m),e?e-25:-24);
    return h&32768?-f:f;
}
uint16_t float_to_half(float f) noexcept {
    uint32_t u; std::memcpy(&u,&f,4);
    const uint32_t sign=(u>>16)&0x8000, mag=u&0x7fffffff;
    if(mag>=0x47800000) return uint16_t(sign|0x7c00|(mag>0x7f800000?0x200:0));
    if(mag<0x33000000) return uint16_t(sign);
    const int e=int(mag>>23)-127;
    const uint32_t m=(mag&0x7fffff)|0x800000;
    const int shift=e<-14?-e-1:13;
    uint32_t rounded=(m+((1u<<(shift-1))-1)+((m>>shift)&1))>>shift;
    if(e>=-14) rounded+=uint32_t(e+14)<<10;
    return uint16_t(sign|rounded);
}
bool encode(const int16_t* w,float d,Block& b,uint16_t& hs,Error* stats) noexcept {
    if(!std::isfinite(d)) return false;
    double ss=0; for(int i=0;i<128;++i) ss+=double(w[i])*w[i];
    // RMS initialization, then least-squares scale fit; keep the best
    // assignment after rounding the actual stored fp16 scale.
    float scale=float(std::sqrt(ss/128)/44*std::abs(d)/8192);
    if(!std::isfinite(scale)||scale>65504) return false;
    uint8_t idx[128]={}; double best=INFINITY; hs=0;
    for(int it=0;it<5;++it){
        uint16_t h=float_to_half(scale); if((h&0x7c00)==0x7c00) return false;
        float s=half_to_float(h); double dot=0, norm=0, err=0; uint8_t cur[128];
        for(int i=0;i<128;++i){
            float x=w[i]*(d/8192); int k=0;
            while(k<15 && x>s*(float(code[k])+code[k+1])*0.5f) ++k;
            cur[i]=uint8_t(k); double c=code[k], delta=double(x)-s*c;
            dot+=x*c; norm+=c*c; err+=delta*delta;
        }
        if(err<best){best=err;hs=h;std::memcpy(idx,cur,128);}
        if(norm==0||s==0) break;
        scale=float(std::max(0.0,dot/norm));
        if(!std::isfinite(scale)||scale>65504) break;
    }
    for(int h=0;h<2;++h) for(int j=0;j<32;++j)
        b.q[h*32+j]=uint8_t(idx[h*64+j]|(idx[h*64+32+j]<<4));
    if(stats) for(int i=0;i<128;++i){double x=w[i]*(d/8192),y=half_to_float(hs)*code[idx[i]],e=x-y;
        stats->ref2+=x*x;stats->approx2+=y*y;stats->cross+=x*y;stats->err2+=e*e;stats->maxabs=std::max(stats->maxabs,std::abs(e));}
    return true;
}
void prepare_act(const void* q8,int n,int8_t* q,float* d,int32_t* c) noexcept {
    const auto* p=static_cast<const uint8_t*>(q8);
    for(int i=0;i<n/32;++i,p+=34){uint16_t h;std::memcpy(&h,p,2);d[i]=half_to_float(h);
        std::memcpy(q+32*i,p+2,32);int s=0;for(int j=0;j<32;++j)s+=q[32*i+j];c[i]=128*s;}
}
Isa best_isa() noexcept {
#if IQ4_X86
    static const Isa isa=[](){unsigned a,b,c,d;
        if(!__get_cpuid(1,&a,&b,&c,&d)|| (c&((1u<<27)|(1u<<28)|(1u<<12)|(1u<<29)))!=((1u<<27)|(1u<<28)|(1u<<12)|(1u<<29))) return Isa::unavailable;
        unsigned lo,hi;asm("xgetbv":"=a"(lo),"=d"(hi):"c"(0));if((lo&6)!=6)return Isa::unavailable;
        if(!__get_cpuid_count(7,0,&a,&b,&c,&d)||!(b&(1u<<5)))return Isa::unavailable;
        if(a>=1&&__get_cpuid_count(7,1,&a,&b,&c,&d)&&(a&(1u<<4)))return Isa::avxvnni;
        return Isa::avx2;}();return isa;
#else
    return Isa::unavailable;
#endif
}
bool supported(Isa i) noexcept {return i!=Isa::unavailable&&int(i)<=int(best_isa());}
#if IQ4_X86
#define AVX2 __attribute__((target("avx2,fma,f16c")))
// VEX prefix forced, with the signed activation in the memory operand.
// The AVX2 copy uses half-biased weights: 2*124*128=31744 < 32768.
template<bool V> AVX2 inline __m256i dot(__m256i w,const int8_t* a){
    if constexpr(V){__m256i s=_mm256_setzero_si256();
        asm("%{vex%} vpdpbusd %2, %1, %0":"+x"(s):"x"(w),"m"(*reinterpret_cast<const __m256i_u*>(a)));return s;
    }else{return _mm256_slli_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w,_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a))),_mm256_set1_epi16(1)),1);}
}
template<bool V> AVX2 inline __m256i lut(){
    return _mm256_broadcastsi128_si256(_mm_setr_epi8(
        (code[0]+128)/(V?1:2),(code[1]+128)/(V?1:2),(code[2]+128)/(V?1:2),(code[3]+128)/(V?1:2),
        (code[4]+128)/(V?1:2),(code[5]+128)/(V?1:2),(code[6]+128)/(V?1:2),(code[7]+128)/(V?1:2),
        char((code[8]+128)/(V?1:2)),char((code[9]+128)/(V?1:2)),char((code[10]+128)/(V?1:2)),char((code[11]+128)/(V?1:2)),
        char((code[12]+128)/(V?1:2)),char((code[13]+128)/(V?1:2)),char((code[14]+128)/(V?1:2)),char((code[15]+128)/(V?1:2))));
}
template<bool V> AVX2 inline __m128 update(__m128 acc,__m256i w0,__m256i w1,__m256i w2,__m256i w3,
                                             __m128 scale,const ActView& a,int i){
    const int8_t* q=a.q+128*i;
    const __m256i p0=dot<V>(w0,q),p1=dot<V>(w1,q+32),p2=dot<V>(w2,q+64),p3=dot<V>(w3,q+96);
    const __m256i h=_mm256_hadd_epi32(_mm256_hadd_epi32(p0,p1),_mm256_hadd_epi32(p2,p3));
    __m128i s=_mm_add_epi32(_mm256_castsi256_si128(h),_mm256_extracti128_si256(h,1));
    s=_mm_sub_epi32(s,_mm_loadu_si128(reinterpret_cast<const __m128i*>(a.correction+4*i)));
    return _mm_fmadd_ps(_mm_cvtepi32_ps(s),_mm_mul_ps(scale,_mm_loadu_ps(a.d+4*i)),acc);
}
AVX2 inline float finish(__m128 s){s=_mm_hadd_ps(s,s);s=_mm_hadd_ps(s,s);return _mm_cvtss_f32(s);}
template<int M,bool V> AVX2 __attribute__((noinline)) void row(Matrix mat,int r,const ActView* a,float* result){
    __m128 a0=_mm_setzero_ps(),a1=a0,a2=a0,a3=a0,a4=a0,a5=a0;
    const int nb=mat.n/128;size_t off=size_t(r)*nb;
    const __m256i table=lut<V>(), mask=_mm256_set1_epi8(15);
    for(int i=0;i<nb;++i){
        const auto* p=reinterpret_cast<const __m256i*>(mat.q[off+i].q);
        const __m256i x=_mm256_load_si256(p),y=_mm256_load_si256(p+1);
        const __m256i w0=_mm256_shuffle_epi8(table,_mm256_and_si256(x,mask));
        const __m256i w1=_mm256_shuffle_epi8(table,_mm256_and_si256(_mm256_srli_epi16(x,4),mask));
        const __m256i w2=_mm256_shuffle_epi8(table,_mm256_and_si256(y,mask));
        const __m256i w3=_mm256_shuffle_epi8(table,_mm256_and_si256(_mm256_srli_epi16(y,4),mask));
        const __m128 scale=_mm_set1_ps(_cvtsh_ss(mat.scale[off+i]));
        a0=update<V>(a0,w0,w1,w2,w3,scale,a[0],i);
        if constexpr(M>=2)a1=update<V>(a1,w0,w1,w2,w3,scale,a[1],i);
        if constexpr(M>=3)a2=update<V>(a2,w0,w1,w2,w3,scale,a[2],i);
        if constexpr(M>=4)a3=update<V>(a3,w0,w1,w2,w3,scale,a[3],i);
        if constexpr(M>=5)a4=update<V>(a4,w0,w1,w2,w3,scale,a[4],i);
        if constexpr(M>=6)a5=update<V>(a5,w0,w1,w2,w3,scale,a[5],i);
    }
    result[0]=finish(a0);
    if constexpr(M>=2)result[1]=finish(a1);
    if constexpr(M>=3)result[2]=finish(a2);
    if constexpr(M>=4)result[3]=finish(a3);
    if constexpr(M>=5)result[4]=finish(a4);
    if constexpr(M>=6)result[5]=finish(a5);
}
// Two row x four token register tile, SysV/GNU x86-64 inline assembly.
// xmm0..7: four sequential FP32 subblock accumulators per row/token;
// ymm8..11: decoded u8 weights; ymm12..15: integer dots/reduction.
// LUT/mask use ymm14/15 only during decode. No vector stack traffic.
// GPR r8/r9: activation byte/metadata offsets; rax: pointer scratch.
#define IQ4_DECODE(P) \
    "vmovdqa %[table], %%ymm14\n\t" \
    "vmovdqa %[mask], %%ymm15\n\t" \
    "vmovdqa (" P "), %%ymm8\n\t" \
    "vmovdqa 32(" P "), %%ymm10\n\t" \
    "vpsrlw $4, %%ymm8, %%ymm9\n\t" \
    "vpsrlw $4, %%ymm10, %%ymm11\n\t" \
    "vpand %%ymm15, %%ymm8, %%ymm8\n\t" \
    "vpand %%ymm15, %%ymm9, %%ymm9\n\t" \
    "vpand %%ymm15, %%ymm10, %%ymm10\n\t" \
    "vpand %%ymm15, %%ymm11, %%ymm11\n\t" \
    "vpshufb %%ymm8, %%ymm14, %%ymm8\n\t" \
    "vpshufb %%ymm9, %%ymm14, %%ymm9\n\t" \
    "vpshufb %%ymm10, %%ymm14, %%ymm10\n\t" \
    "vpshufb %%ymm11, %%ymm14, %%ymm11\n\t"
#define IQ4_DOT(W,T,OFF) \
    ".if %c[vnni]\n\t" \
    "vpxor %%ymm" T ", %%ymm" T ", %%ymm" T "\n\t" \
    "%{vex%} vpdpbusd " OFF "(%%rax,%%r8), %%ymm" W ", %%ymm" T "\n\t" \
    ".else\n\t" \
    "vpmaddubsw " OFF "(%%rax,%%r8), %%ymm" W ", %%ymm" T "\n\t" \
    "vpmaddwd %[ones], %%ymm" T ", %%ymm" T "\n\t" \
    "vpslld $1, %%ymm" T ", %%ymm" T "\n\t" \
    ".endif\n\t"
#define IQ4_TOKEN(Q,D,C,SC,A) \
    "movq " Q "(%[act]), %%rax\n\t" \
    IQ4_DOT("8","12","0") IQ4_DOT("9","13","32") \
    IQ4_DOT("10","14","64") IQ4_DOT("11","15","96") \
    "vphaddd %%ymm13, %%ymm12, %%ymm12\n\t" \
    "vphaddd %%ymm15, %%ymm14, %%ymm14\n\t" \
    "vphaddd %%ymm14, %%ymm12, %%ymm12\n\t" \
    "vextracti128 $1, %%ymm12, %%xmm13\n\t" \
    "vpaddd %%xmm13, %%xmm12, %%xmm12\n\t" \
    "movq " C "(%[act]), %%rax\n\t" \
    "vpsubd (%%rax,%%r9), %%xmm12, %%xmm12\n\t" \
    "vcvtdq2ps %%xmm12, %%xmm12\n\t" \
    "vpxor %%xmm13, %%xmm13, %%xmm13\n\t" \
    "vpinsrw $0, (" SC "), %%xmm13, %%xmm13\n\t" \
    "vcvtph2ps %%xmm13, %%xmm13\n\t" \
    "vshufps $0, %%xmm13, %%xmm13, %%xmm13\n\t" \
    "movq " D "(%[act]), %%rax\n\t" \
    "vmulps (%%rax,%%r9), %%xmm13, %%xmm13\n\t" \
    "vfmadd231ps %%xmm13, %%xmm12, %%xmm" A "\n\t"
#define IQ4_TOKENS(SC,A,B,C,D) \
    IQ4_TOKEN("0","8","16",SC,A) \
    ".if %c[mt] >= 2\n\t" IQ4_TOKEN("24","32","40",SC,B) ".endif\n\t" \
    ".if %c[mt] >= 3\n\t" IQ4_TOKEN("48","56","64",SC,C) ".endif\n\t" \
    ".if %c[mt] >= 4\n\t" IQ4_TOKEN("72","80","88",SC,D) ".endif\n\t"
#define IQ4_FIN(A,O,OFF) \
    "vhaddps %%xmm" A ", %%xmm" A ", %%xmm" A "\n\t" \
    "vhaddps %%xmm" A ", %%xmm" A ", %%xmm" A "\n\t" \
    "vmovss %%xmm" A ", " OFF "(" O ")\n\t"
template<int M,bool V> AVX2 __attribute__((noinline)) void pair_row(Matrix g,Matrix u,int r,int ur,const ActView* a,float* gg,float* uu){
    static_assert(M>=1&&M<=4);
    static_assert(sizeof(ActView)==24 && offsetof(ActView,d)==8 && offsetof(ActView,correction)==16);
    alignas(32) static constexpr auto table=[](){std::array<uint8_t,32> v{};for(int j=0;j<32;++j)v[j]=uint8_t((code[j%16]+128)/(V?1:2));return v;}();
    alignas(32) static constexpr auto mask=[](){std::array<uint8_t,32> v{};for(auto& x:v)x=15;return v;}();
    alignas(32) static constexpr auto ones=[](){std::array<int16_t,16> v{};for(auto& x:v)x=1;return v;}();
    int nb=g.n/128;size_t go=size_t(r)*nb,uo=size_t(ur)*nb;
    const Block* gq=g.q+go;const Block* uq=u.q+uo;
    const uint16_t* gs=g.scale+go;const uint16_t* us=u.scale+uo;
    asm volatile(
        "vxorps %%xmm0, %%xmm0, %%xmm0\n\t" "vxorps %%xmm4, %%xmm4, %%xmm4\n\t"
        ".if %c[mt] >= 2\n\t" "vxorps %%xmm1, %%xmm1, %%xmm1\n\t" "vxorps %%xmm5, %%xmm5, %%xmm5\n\t" ".endif\n\t"
        ".if %c[mt] >= 3\n\t" "vxorps %%xmm2, %%xmm2, %%xmm2\n\t" "vxorps %%xmm6, %%xmm6, %%xmm6\n\t" ".endif\n\t"
        ".if %c[mt] >= 4\n\t" "vxorps %%xmm3, %%xmm3, %%xmm3\n\t" "vxorps %%xmm7, %%xmm7, %%xmm7\n\t" ".endif\n\t"
        "xorq %%r8, %%r8\n\t" "xorq %%r9, %%r9\n\t"
        "1:\n\t"
        IQ4_DECODE("%[gq]") IQ4_TOKENS("%[gs]","0","1","2","3")
        IQ4_DECODE("%[uq]") IQ4_TOKENS("%[us]","4","5","6","7")
        "addq $64, %[gq]\n\t" "addq $64, %[uq]\n\t" "addq $2, %[gs]\n\t" "addq $2, %[us]\n\t"
        "addq $128, %%r8\n\t" "addq $16, %%r9\n\t" "decl %[nb]\n\t" "jnz 1b\n\t"
        IQ4_FIN("0","%[gg]","0") IQ4_FIN("4","%[uu]","0")
        ".if %c[mt] >= 2\n\t" IQ4_FIN("1","%[gg]","4") IQ4_FIN("5","%[uu]","4") ".endif\n\t"
        ".if %c[mt] >= 3\n\t" IQ4_FIN("2","%[gg]","8") IQ4_FIN("6","%[uu]","8") ".endif\n\t"
        ".if %c[mt] >= 4\n\t" IQ4_FIN("3","%[gg]","12") IQ4_FIN("7","%[uu]","12") ".endif\n\t"
        "vzeroupper\n\t"
        :[gq]"+&r"(gq),[uq]"+&r"(uq),[gs]"+&r"(gs),[us]"+&r"(us),[nb]"+&r"(nb)
        :[act]"r"(a),[gg]"r"(gg),[uu]"r"(uu),[mt]"i"(M),[vnni]"i"(V?1:0),[table]"m"(table),[mask]"m"(mask),[ones]"m"(ones)
        :"rax","r8","r9","cc","memory","ymm0","ymm1","ymm2","ymm3","ymm4","ymm5","ymm6","ymm7",
         "ymm8","ymm9","ymm10","ymm11","ymm12","ymm13","ymm14","ymm15");
}
#include "iq4_m6.inl"
#undef IQ4_DECODE
#undef IQ4_DOT
#undef IQ4_TOKEN
#undef IQ4_TOKENS
#undef IQ4_FIN
template<int M,bool V> void run(Matrix g,const Matrix* u,const ActView* a,float* const* o,int r0,int r1){
    int r=r0;
    if(u){for(;r<r1;++r){float gg[M],uu[M];if constexpr(M==6)pair_row6<V>(g,*u,r,r,a,gg,uu);else pair_row<M,V>(g,*u,r,r,a,gg,uu);
        for(int t=0;t<M;++t)o[t][r]=(gg[t]/(1.f+std::exp(-gg[t])))*uu[t];}}
    else {for(;r+1<r1;r+=2){float gg[M],uu[M];if constexpr(M==6)pair_row6<V>(g,g,r,r+1,a,gg,uu);else pair_row<M,V>(g,g,r,r+1,a,gg,uu);
        for(int t=0;t<M;++t){o[t][r]=gg[t];o[t][r+1]=uu[t];}}
        if(r<r1){float gg[M];if constexpr(M==6)pair_row6<V,false>(g,g,r,r,a,gg,gg);else row<M,V>(g,r,a,gg);for(int t=0;t<M;++t)o[t][r]=gg[t];}}
}
template<bool V> void dispatch(Matrix g,const Matrix* u,const ActView* a,int m,float* const* o,int r0,int r1){
    switch(m){case 1:run<1,V>(g,u,a,o,r0,r1);break;case 2:run<2,V>(g,u,a,o,r0,r1);break;
    case 3:run<3,V>(g,u,a,o,r0,r1);break;case 4:run<4,V>(g,u,a,o,r0,r1);break;case 6:run<6,V>(g,u,a,o,r0,r1);break;
    
    default:run<4,V>(g,u,a,o,r0,r1);dispatch<V>(g,u,a+4,m-4,o+4,r0,r1);}
}
#endif
static bool valid(Matrix m,int r0,int r1){return m.q&&m.scale&&m.n>0&&m.n%128==0&&r0>=0&&r1>=r0&&r1<=m.rows;}
static bool execute(Isa i,Matrix g,const Matrix* u,const ActView* a,int m,float* const* o,int r0,int r1){
    if(!supported(i)||!valid(g,r0,r1)||m<1||m>8||!a||!o||(u&&(!valid(*u,r0,r1)||u->n!=g.n)))return false;
    for(int t=0;t<m;++t)if(!a[t].q||!a[t].d||!a[t].correction||!o[t])return false;
#if IQ4_X86
    if(i==Isa::avxvnni)dispatch<true>(g,u,a,m,o,r0,r1);else dispatch<false>(g,u,a,m,o,r0,r1);return true;
#else
    return false;
#endif
}
bool rows(Isa i,Matrix g,const ActView* a,int m,float* const* o,int r0,int r1) noexcept{return execute(i,g,nullptr,a,m,o,r0,r1);}
bool gate_up(Isa i,Matrix g,Matrix u,const ActView* a,int m,float* const* o,int r0,int r1) noexcept{return execute(i,g,&u,a,m,o,r0,r1);}
}
