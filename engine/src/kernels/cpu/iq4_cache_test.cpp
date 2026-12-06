#include "iq4_cache.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
using namespace strata::kernels::cpu::iq4;
static void check(bool b){if(!b)std::abort();}
static bool build(void* ctx,int role,Block* q,uint16_t* s,Shape sh){
    if(!ctx)return false;
    for(size_t i=0;i<size_t(sh.n/128)*sh.rows;++i){std::memset(q[i].q,role+*static_cast<int*>(ctx),64);s[i]=float_to_half(0.01f);}
    return true;
}
int main(){
    if(!supported(Isa::avx2)){std::puts("SKIP: AVX2 unavailable");return 77;}
    const Shape sh[3]={{128,16},{128,16},{128,16}};int v=3;
    Cache disabled;check(!disabled.acquire(1,sh,build,&v)&&disabled.charged()==0);
    Cache c(8192,4,2);size_t meta=c.charged();
    check(!c.acquire(1,sh,build,&v));auto a=c.acquire(1,sh,build,&v);check(bool(a));
    check(c.lookup(1)==a&&!c.lookup(2));
    check(c.charged()==meta+4096&&c.charged()<=8192);
    check(reinterpret_cast<uintptr_t>(a->matrix(0).q)%64==0&&a->matrix(2).q[0].q[0]==5);
    v=10;check(!c.acquire(2,sh,build,&v));check(!c.acquire(2,sh,build,&v));
    const int32_t resident[]={-1,7,-1,-1};c.retire_resident(0,resident,4);check(!c.lookup(1));check(!c.acquire(1,sh,build,&v));check(a->matrix(0).q[0].q[0]==3);
    a.reset();auto b=c.acquire(2,sh,build,&v);check(bool(b)&&b->matrix(0).q[0].q[0]==10&&c.charged()<=8192);
    b.reset();check(!c.acquire(3,sh,build,nullptr));check(!c.acquire(3,sh,build,nullptr));check(c.charged()<=8192);
    Cache::Lease surviving;{Cache t(8192,5,1);surviving=t.acquire(4,sh,build,&v);check(bool(surviving));}
    check(surviving->matrix(1).q[0].q[0]==11);surviving.reset();
    std::puts("PASS: disabled, frequency, page budget, active leases, retirement, failed builder, source lifetime");
}
