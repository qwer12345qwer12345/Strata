#include "iq4_runtime.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
using namespace strata::kernels::cpu::iq4;
static void check(bool b){if(!b)std::abort();}
static bool build(void*,int role,Block* q,uint16_t* s,Shape sh){
    for(size_t i=0;i<size_t(sh.n/128)*sh.rows;++i){for(size_t j=0;j<64;++j)q[i].q[j]=uint8_t(i*37+j*13+role*71);s[i]=float_to_half(.0005f*(role+1));}
    return true;
}
static void prepare(Activation& a,int seed){
    std::array<uint8_t,4*34> raw{};
    for(int g=0;g<4;++g){uint16_t h=float_to_half(.003f*(g+1));std::memcpy(raw.data()+34*g,&h,2);
        for(int j=0;j<32;++j)raw[34*g+2+j]=uint8_t(seed+g*71+j*11);}
    check(a.allocate(128));a.load(raw.data());auto v=a.view();
    for(int g=0;g<4;++g){int s=0;for(int j=0;j<32;++j)s+=v.q[32*g+j];check(v.correction[g]==128*s);check(v.d[g]==half_to_float(float_to_half(.003f*(g+1))));}
}
int main(){
    if(!supported(Isa::avx2)){std::puts("SKIP: AVX2 unavailable");return 77;}
    Cache c(32768,8,2);const Shape sh[3]={{128,128},{128,128},{128,128}};
    // 384 blocks require 28 KiB of page-rounded storage; metadata is charged too.
    // Use a larger budget for a two-expert sharing test.
    Cache cache(131072,8,2);
    check(!cache.lookup(1));check(!cache.acquire(1,sh,build,nullptr));check(bool(cache.acquire(1,sh,build,nullptr)));
    check(!cache.acquire(2,sh,build,nullptr));check(bool(cache.acquire(2,sh,build,nullptr)));
    check(cache.charged()<=131072&&c.charged()<=32768);
    Activation gate[6],down[2][6];Job jobs[2];
    for(int t=0;t<6;++t){prepare(gate[t],t*19);for(int e=0;e<2;++e)prepare(down[e][t],t*19+e*41);}
    for(int e=0;e<2;++e){auto& j=jobs[e];j.lease=cache.lookup(e+1);check(bool(j.lease));j.isa=Isa::avx2;
        for(int t=0;t<6;++t){j.gu[t]=gate[t].view();j.down[t]=&down[e][t];j.dn[t]=down[e][t].view();}}
    check(jobs[0].gu[5].q==jobs[1].gu[5].q&&jobs[0].dn[5].q!=jobs[1].dn[5].q);
    // Promotion must not invalidate a worker already holding an immutable lease.
    int32_t resident[3]={-1,4,-1};cache.retire_resident(0,resident,3);check(!cache.lookup(1));
    for(auto& j:jobs){float reference[6][128]{},split[6][128]{};float* r[6];float* s[6];for(int t=0;t<6;++t){r[t]=reference[t];s[t]=split[t];}
        for(bool gu:{true,false}){auto run=[&](float** out,int first,int last){check(gu?j.gate_up(6,out,first,last):j.down_rows(6,out,first,last));};
            run(r,0,128);std::thread a([&]{run(s,0,37);}),b([&]{run(s,37,91);}),c2([&]{run(s,91,128);});a.join();b.join();c2.join();
            check(std::memcmp(reference,split,sizeof reference)==0);}}
    jobs[0].lease.reset();cache.retire(1);check(!cache.lookup(1));check(cache.charged()<=131072);
    std::puts("PASS: shared layer sidecars, four Q8_0 sums per block, distinct Down, M=6 split ranges and VRAM retirement");
}
