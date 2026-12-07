// TQ2_T cross-matrix parity and interleaved A/B benchmark (no model required).
#include "strata/kernels/cpu/tq_cpu.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strata::kernels::cpu;
using namespace strata::kernels::cpu::tq_detail;

namespace {
struct Outputs {
    std::vector<float> v;
    std::array<float*, kTqMaxTokens> p{};
    explicit Outputs(int nr) : v((size_t)nr*kTqMaxTokens) {
        for (int t=0; t<kTqMaxTokens; ++t) p[t] = v.data()+(size_t)t*nr;
        clear();
    }
    void clear() { std::memset(v.data(),0x5a,v.size()*sizeof(float)); }
    bool same(const Outputs& b) const {
        return v.size()==b.v.size() && std::memcmp(v.data(),b.v.data(),v.size()*sizeof(float))==0;
    }
};

struct Fixture {
    int n, rows, kb;
    size_t rb, off, astride;
    std::vector<uint8_t> blob, q8;
    std::vector<TqAct> acts;
    std::array<const TqAct*,kTqMaxTokens> a{};
    std::array<const void*,kTqMaxTokens> raw{};
    Fixture(int dim, int nr, int bits, int pad, bool extreme)
        : n(dim), rows(nr), kb(bits), rb((size_t)(n/128)*(2+4*kb)+pad+(n<128 && pad==0?1:0)),
          off(rb*rows+17), astride((size_t)(n/32)*34+1), blob(off+rb*rows),
          q8(astride*kTqMaxTokens), acts(kTqMaxTokens) {
        uint32_t seed=0x12345678u+(uint32_t)n+(uint32_t)rows;
        auto rnd=[&](){seed=1664525u*seed+1013904223u; return seed>>8;};
        for (auto& b:blob) b=(uint8_t)rnd();
        for (auto& b:q8) b=(uint8_t)rnd();
        // Finite fp16 scales only, including signed zero, subnormal, and
        // largest finite values. Both rows and tokens have independent data.
        const uint16_t limits[]={0,0x8000,1,0x8001,0x03ff,0x0400,0x7bff,0xfbff,0x3c00,0xbc00};
        auto scale=[&](uint8_t* b,int j) {
            const uint16_t h=extreme ? limits[(unsigned)j%10] :
                (uint16_t)((rnd()&0x83ffu)|((8+rnd()%7)<<10));
            std::memcpy(b,&h,2);
        };
        for (int m=0;m<2;++m) for(int r=0;r<rows;++r) for(int i=0;i<n/128;++i) {
            uint8_t* b=blob.data()+(m?off:0)+(size_t)r*rb+(size_t)i*(2+4*kb);
            scale(b,r+3*i+5*m);
            if(extreme && (r+i+m)%3!=0) std::memset(b+2,(r+i+m)&1?0xff:0,4*kb);
        }
        for(int t=0;t<kTqMaxTokens;++t) {
            uint8_t* q=q8.data()+(size_t)t*astride;
            for(int i=0;i<n/32;++i) {
                scale(q+34*i,t+3*i);
                if(extreme) for(int j=0;j<32;++j)
                    q[34*i+2+j]=(uint8_t)(((j+t+i)&1)?127:-128);
            }
            raw[t]=q;
            unpack_act(q,n,acts[t]);
            a[t]=&acts[t];
        }
    }
    const uint8_t* gate() const { return blob.data(); }
    const uint8_t* up() const { return blob.data()+off; }
};

bool supported(int nt) { return (nt>=1 && nt<=4) || nt==6; }

bool expected_vnni() {
#if STRATA_AVXVNNI && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    const char* v=std::getenv("STRATA_TQ_AVXVNNI");
    return cpu_avxvnni_ok() && !(v && v[0]=='0');
#else
    return false;
#endif
}

bool fused(const Fixture& f,int nt,int r0,int r1,Outputs& g,Outputs& u) {
    return tq_gu_rows_avx2_fused(f.kb,tq_state_table(),f.gate(),f.up(),f.rb,f.n,
                               f.a.data(),nt,g.p.data(),u.p.data(),r0,r1);
}
void separate(const Fixture& f,int nt,int r0,int r1,Outputs& g,Outputs& u,bool scalar) {
    const auto run=scalar?tq_rows_scalar:tq_rows_avx2;
    run(f.kb,tq_state_table(),f.gate(),f.rb,f.n,f.a.data(),nt,g.p.data(),r0,r1);
    run(f.kb,tq_state_table(),f.up(),f.rb,f.n,f.a.data(),nt,u.p.data(),r0,r1);
}

int parity() {
    int checks=0, native=0, fallback=0;
    for(int n:{0,128,129,256,384,1024,2560,5120})
    for(int nr:{7,8}) for(bool edge:{false,true}) for(int pad:{0,3})
    for(int kb:{8,6}) {
        Fixture f(n,nr,kb,pad,edge);
        Outputs g(nr),u(nr),vg(nr),vu(nr),fg(nr),fu(nr),ref(nr),got(nr),sentinel(nr);
        for(int nt=1;nt<=8;++nt)
        for(const auto& range:std::array<std::array<int,2>,4>{{{0,nr},{1,nr},{1,nr-1},{nr,nr}}}) {
            const int r0=range[0],r1=range[1];
            g.clear();u.clear();vg.clear();vu.clear();fg.clear();fu.clear();ref.clear();got.clear();
            separate(f,nt,r0,r1,g,u,true);
            separate(f,nt,r0,r1,vg,vu,false);
            const bool used=fused(f,nt,r0,r1,fg,fu);
            const bool expect=expected_vnni() && kb==8 && supported(nt) && n>0 && n%128==0 && r0<r1;
            const int type=kb==8?144:145;
            tq_gu_rows(TqIsa::scalar,type,f.gate(),f.rb,f.off,n,f.raw.data(),nt,ref.p.data(),r0,r1);
            tq_gu_rows(TqIsa::avx2,type,f.gate(),f.rb,f.off,n,f.raw.data(),nt,got.p.data(),r0,r1);
            if(used!=expect || !g.same(vg) || !u.same(vu) || !ref.same(got) ||
               (used?(!g.same(fg)||!u.same(fu)):(!sentinel.same(fg)||!sentinel.same(fu)))) {
                std::fprintf(stderr,"memcmp FAIL n=%d nt=%d kb=%d rows=[%d,%d)/%d edge=%d pad=%d fused=%d expected=%d\n",
                             n,nt,kb,r0,r1,nr,(int)edge,pad,(int)used,(int)expect);
                return 1;
            }
            ++checks;
            if(used) ++native; else ++fallback;
        }
    }
    // Down is the public tq_rows path, not the fused GU entry, even with
    // GU_FUSED=1 and WIDE=1. Use the production 640-wide Down geometry.
    Fixture down(640,8,8,0,false);
    Outputs ds(8), dv(8);
    for(int nt=1;nt<=8;++nt) {
        ds.clear(); dv.clear();
        tq_rows(TqIsa::scalar,144,down.gate(),down.rb,down.n,down.raw.data(),nt,ds.p.data(),1,8);
        tq_rows(TqIsa::avx2,144,down.gate(),down.rb,down.n,down.raw.data(),nt,dv.p.data(),1,8);
        if(!ds.same(dv)) { std::fprintf(stderr,"Down memcmp FAIL nt=%d\n",nt); return 1; }
    }
    std::puts("Down scalar/dispatch memcmp PASS: nt=1..8");
    std::printf("GU scalar/dispatch/direct memcmp PASS: %d cases; native fused=%d fallback=%d\n",
                checks,native,fallback);
    return 0;
}

bool set_env(const char* name,const char* value) {
#if defined(_WIN32)
    return _putenv_s(name,value)==0;
#else
    return setenv(name,value,1)==0;
#endif
}
int bench() {
    // The normal dispatcher caches switches. Configure the comparator before
    // the first call; the explicit candidate entry bypasses only GU_FUSED.
    if(!set_env("STRATA_TQ_AVXVNNI","1") || !set_env("STRATA_TQ_AVXVNNI_WIDE","1") ||
       !set_env("STRATA_TQ_AVXVNNI_PAIR","0") || !set_env("STRATA_TQ_AVXVNNI_NARROW","0")) return 2;
    if(!expected_vnni()) { std::puts("SKIP: compiled AVX-VNNI GU kernel required"); return 77; }
    constexpr int rows=8192,n=2560,reps=8;
    Fixture f(n,rows,8,0,false);
    Outputs g(rows),u(rows),fg(rows),fu(rows);
    using Clock=std::chrono::steady_clock;
    for(int nt:{1,2,3,4,6}) {
        separate(f,nt,0,rows,g,u,false);
        if(!fused(f,nt,0,rows,fg,fu) || !g.same(fg) || !u.same(fu)) {
            std::fprintf(stderr,"benchmark parity FAIL nt=%d\n",nt); return 1;
        }
        double wide_sec=0,fused_sec=0;
        auto wide=[&](){const auto s=Clock::now();separate(f,nt,0,rows,g,u,false);
                        wide_sec+=std::chrono::duration<double>(Clock::now()-s).count();};
        auto candidate=[&](){const auto s=Clock::now();const bool ok=fused(f,nt,0,rows,fg,fu);
                             fused_sec+=std::chrono::duration<double>(Clock::now()-s).count();return ok;};
        for(int j=0;j<reps;++j) {
            if(j&1) { if(!candidate()) return 1; wide(); }
            else { wide(); if(!candidate()) return 1; }
        }
        if(!g.same(fg)||!u.same(fu)) return 1;
        const double blocks=(double)reps*rows*(n/128);
        const double bytes=blocks*2*34;
        std::printf("nt=%d WIDE(2x) %.3f us %.3f ns/GU-block %.3f GB/s | GU_FUSED %.3f us %.3f ns/GU-block %.3f GB/s | %.3fx\n",
                    nt,wide_sec*1e6/reps,wide_sec*1e9/blocks,bytes/wide_sec/1e9,
                    fused_sec*1e6/reps,fused_sec*1e9/blocks,bytes/fused_sec/1e9,wide_sec/fused_sec);
    }
    return 0;
}
} // namespace

int main(int argc,char** argv) {
    if(!cpu_avx2_ok()) { std::puts("SKIP: AVX2 required"); return 77; }
    if(argc==2 && std::strcmp(argv[1],"--bench")==0) return bench();
    if(argc!=1) { std::fprintf(stderr,"usage: %s [--bench]\n",argv[0]); return 2; }
    return parity();
}
