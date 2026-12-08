// Native Down parity and rotating A/B/C benchmark, production LUT and stride.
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
constexpr int K=kTqMaxTokens;
constexpr std::array<TqDownKernel,4> modes{TqDownKernel::wide,TqDownKernel::pair,TqDownKernel::pair_v2,TqDownKernel::down_nb5};
constexpr std::array<TqDownKernel,3> bench_modes{TqDownKernel::wide,TqDownKernel::pair_v2,TqDownKernel::down_nb5};
struct Outputs {
    std::vector<float> v;
    std::array<float*,K> p{};
    explicit Outputs(int nr):v((size_t)nr*K) {
        for(int t=0;t<K;++t) p[t]=v.data()+(size_t)t*nr;
        clear();
    }
    void clear(){std::memset(v.data(),0x5a,v.size()*sizeof(float));}
    bool same(const Outputs& b) const {
        return v.size()==b.v.size() && std::memcmp(v.data(),b.v.data(),v.size()*sizeof(float))==0;
    }
};
struct Fixture {
    int n,nr;
    size_t rb,astride;
    std::vector<uint8_t> weights,q8;
    std::array<TqAct,K> acts{};
    std::array<const TqAct*,K> a{};
    std::array<const void*,K> raw{};
    size_t offset;
    Fixture(int dim,int rows,int pad,int off,bool edge)
        :n(dim),nr(rows),rb((size_t)(n/128)*34+pad),astride((size_t)(n/32)*34),
         weights(rb*nr+off),q8(astride*K),offset((size_t)off) {
        uint32_t seed=42u+(uint32_t)n+(uint32_t)nr;
        auto rnd=[&](){seed=1664525u*seed+1013904223u;return seed>>8;};
        for(auto& b:weights)b=(uint8_t)rnd();
        for(auto& b:q8)b=(uint8_t)rnd();
        constexpr uint16_t h[]={0,0x8000,1,0x8001,0x03ff,0x0400,0x7bff,0xfbff,0x3c00,0xbc00};
        auto scale=[&](uint8_t* b,int j){
            const uint16_t d=edge?h[(unsigned)j%10]:(uint16_t)((rnd()&0x83ffu)|((8+rnd()%7)<<10));
            std::memcpy(b,&d,2);
        };
        for(int r=0;r<nr;++r)for(int i=0;i<n/128;++i){
            uint8_t* b=weights.data()+offset+(size_t)r*rb+34*i;
            scale(b,r+3*i);
            if(edge&&(r+i)%3)std::memset(b+2,(r+i)&1?255:0,32);
        }
        for(int t=0;t<K;++t){
            uint8_t* q=q8.data()+(size_t)t*astride;
            for(int i=0;i<n/32;++i){
                scale(q+34*i,t+3*i);
                if(edge)for(int j=0;j<32;++j)q[34*i+2+j]=(uint8_t)(((t+i+j)&1)?127:-128);
            }
            raw[t]=q;unpack_act(q,n,acts[t]);a[t]=&acts[t];
        }
    }
    const uint8_t* w()const{return weights.data()+offset;}
};
bool call(const Fixture& f,TqDownKernel mode,int nt,int r0,int r1,Outputs& o) {
    return tq_rows_avx2_down(mode,tq_state_table(),f.w(),f.rb,f.n,f.a.data(),nt,o.p.data(),r0,r1);
}
bool master_off(){
    const char* v=std::getenv("STRATA_TQ_AVXVNNI");return v&&v[0]=='0';
}
int parity(){
    Fixture probe(128,2,0,0,false);
    Outputs probeout(2),sentinel(2);
    const bool direct=call(probe,TqDownKernel::down_nb5,1,0,2,probeout);
    if(master_off()&&direct)return 1;
    if(!direct&&!probeout.same(sentinel))return 1;
    if(!direct&&!master_off()){std::puts("SKIP: native AVX-VNNI/PAIR_V2 unavailable");return 77;}
    int cases=0, quad=0, unrolled=0, fallback=0;
    for(int n:{128,256,384,640,1024,2560,5120})
    for(int nr:{1,2,3,4,5,7,8,9,2559,2560,2561}){
        if(nr>9&&n!=640)continue;
        for(int pad:{0,3})for(int off:{0,1,31,63})for(bool edge:{false,true}){
            Fixture f(n,nr,pad,off,edge);
            Outputs ref(nr),actual(nr),out(nr),unchanged(nr);
            for(int nt=1;nt<=K;++nt)
            for(const auto& range:std::array<std::array<int,2>,4>{{{0,nr},{1,nr},{0,nr-1},{nr,nr}}}){
                const int r0=range[0],r1=range[1];
                ref.clear();actual.clear();
                tq_rows(TqIsa::scalar,144,f.w(),f.rb,n,f.raw.data(),nt,ref.p.data(),r0,r1);
                tq_rows(TqIsa::avx2,144,f.w(),f.rb,n,f.raw.data(),nt,actual.p.data(),r0,r1);
                if(!ref.same(actual)){
                    std::fprintf(stderr,"public memcmp FAIL n=%d nr=%d nt=%d range=%d:%d pad=%d off=%d edge=%d\n",n,nr,nt,r0,r1,pad,off,(int)edge);return 1;
                }
                for(auto mode:modes){
                    out.clear();const bool ok=call(f,mode,nt,r0,r1,out);
                    if(ok!=direct||(ok?!out.same(ref):!out.same(unchanged))){
                        std::fprintf(stderr,"direct memcmp FAIL mode=%d n=%d nr=%d nt=%d range=%d:%d pad=%d off=%d edge=%d\n",(int)mode,n,nr,nt,r0,r1,pad,off,(int)edge);return 1;
                    }
                }
                ++cases;
                if(direct&&n==640&&f.rb==170&&nt<=2&&r1-r0>=4)++quad;
                else if(direct&&n==640&&f.rb==170&&(nt==3||nt==4||nt==6)&&r1-r0>=2)++unrolled;
                else ++fallback;
            }
        }
    }
    // Invalid/partial shapes must return false before touching output.
    for(int n:{0,127,129,kTqMaxN+128}){
        probeout.clear();
        if(tq_rows_avx2_down(TqDownKernel::down_nb5,tq_state_table(),probe.w(),probe.rb,n,
                             probe.a.data(),1,probeout.p.data(),0,2)||!probeout.same(sentinel))return 1;
    }
    std::printf("Down scalar/public/WIDE/PAIR/PAIR_V2/DOWN_NB5 memcmp PASS cases=%d failures=0 quad_cases=%d unrolled_cases=%d fallback_cases=%d\n",cases,quad,unrolled,fallback);
    return 0;
}
int bench(){
    constexpr int n=640,nr=2560,reps=60;
    Fixture f(n,nr,0,0,false);
    Outputs ref(nr),w(nr),p(nr),v(nr);
    std::array<Outputs*,3> o{&w,&p,&v};
    if(f.rb!=170)return 2;
    using Clock=std::chrono::steady_clock;
    constexpr int order[6][3]={{0,1,2},{1,2,0},{2,0,1},{2,1,0},{1,0,2},{0,2,1}};
    for(int nt:{1,2,3,4,6}){
        ref.clear();tq_rows_scalar(8,tq_state_table(),f.w(),f.rb,n,f.a.data(),nt,ref.p.data(),0,nr);
        for(int m=0;m<3;++m){
            o[m]->clear();
            if(!call(f,bench_modes[m],nt,0,nr,*o[m])){std::puts("SKIP: native AVX-VNNI required");return 77;}
            if(!ref.same(*o[m]))return 1;
        }
        double sec[3]={};
        for(int j=0;j<reps;++j)for(int k=0;k<3;++k){
            const int m=order[j%6][k];
            const auto start=Clock::now();
            if(!call(f,bench_modes[m],nt,0,nr,*o[m]))return 1;
            sec[m]+=std::chrono::duration<double>(Clock::now()-start).count();
        }
        for(auto* x:o)if(!ref.same(*x))return 1;
        const double blocks=(double)reps*nr*(n/128);
        std::printf("nt=%d n=%d rows=%d stride=%zu reps=%d WIDE=%.3f PAIR_V2=%.3f DOWN_NB5=%.3f ns/block WIDE/NB5=%.3fx V2/NB5=%.3fx\n",
                    nt,n,nr,f.rb,reps,sec[0]*1e9/blocks,sec[1]*1e9/blocks,sec[2]*1e9/blocks,sec[0]/sec[2],sec[1]/sec[2]);
    }
    return 0;
}
}
int main(int argc,char** argv){
    if(!cpu_avx2_ok()){std::puts("SKIP: AVX2 required");return 77;}
    return argc==2&&std::strcmp(argv[1],"--bench")==0?bench():parity();
}
