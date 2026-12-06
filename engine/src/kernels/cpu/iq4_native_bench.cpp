// Experimental benchmark: link the ACTUAL Strata TQ CPU backend, not a mock.
#include "iq4_tq_adapter.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
using namespace strata::kernels::cpu;
namespace x=iq4;
static void check(bool ok,const char* what){if(!ok){std::fprintf(stderr,"FAIL: %s\n",what);std::exit(1);}}
using Clock=std::chrono::steady_clock;
struct Act {
    std::vector<uint8_t> raw[8];std::vector<int8_t> q[8];std::vector<float> d[8];std::vector<int32_t> c[8];
    const void* ptr[8];x::ActView views[8];
    Act(int n,std::mt19937& g){for(int t=0;t<8;++t){raw[t].resize(n/32*34);q[t].resize(n);d[t].resize(n/32);c[t].resize(n/32);
        for(int b=0;b<n/32;++b){uint16_t h=x::float_to_half(.001f*(1+b%17));std::memcpy(raw[t].data()+34*b,&h,2);
            for(int j=0;j<32;++j)raw[t][34*b+2+j]=uint8_t(g());}
        ptr[t]=raw[t].data();x::prepare_act(ptr[t],n,q[t].data(),d[t].data(),c[t].data());views[t]={q[t].data(),d[t].data(),c[t].data()};}}
};
struct Out {std::vector<float> v[8];float* p[8];explicit Out(int n){for(int t=0;t<8;++t){v[t].resize(n);p[t]=v[t].data();}}};
static void show_error(const char* label,const x::Error& e){
    double cos=e.cross/std::sqrt(e.ref2*e.approx2),rel=std::sqrt(e.err2/e.ref2);
    std::printf("%s cosine=%.8f relative_L2=%.8f max_abs=%.8g\n",label,cos,rel,e.maxabs);
    check(std::isfinite(rel)&&cos>.98&&rel<.20,"experimental synthetic quality threshold");
}
int main(int argc,char** argv){
    // Usage: iq4_native_bench [native_MiB=0 (verify only)] [type=145] [seconds_per_arm=2].
    int mib=argc>1?std::atoi(argv[1]):0,type=argc>2?std::atoi(argv[2]):145,seconds=argc>3?std::atoi(argv[3]):2;
    check(mib>=0&&mib<=1024&&(type==145||type==146)&&seconds>=1&&seconds<=30,"arguments");
    if(!x::supported(x::Isa::avx2)||!tq_isa_ok(TqIsa::avx2)){std::puts("SKIP: AVX2 unavailable");return 77;}
    // Force the original AVX2 baseline, even if the environment requests the
    // repository's separate experimental TQ AVX-VNNI arithmetic.
    if(setenv("STRATA_TQ_AVXVNNI","0",1)!=0){std::perror("setenv");return 1;}
    // Fixed expert dimensions; use valid random TQ streams, not a trained model.
    const int H=mib?2560:256,F=mib?640:128;const size_t nb=size_t(H)*F/128,total=3*nb,bs=tq_block_bytes(type),native_bytes=total*bs;
    size_t ne=mib?(size_t(mib)*1048576+native_bytes-1)/native_bytes:1;
    std::printf("type=%d native_MiB=%.2f iq4_MiB=%.2f experts=%zu\n",type,ne*native_bytes/1048576.,ne*total*66/1048576.,ne);std::fflush(stdout);
    auto setup=Clock::now();std::mt19937 rng(334);std::vector<uint8_t> raw(ne*native_bytes);
    std::vector<x::Block> q(ne*total);std::vector<uint16_t> sc(ne*total);x::Error weights;
    // Repack only eight distinct synthetic experts; replicate their bytes
    // into disjoint physical pages so setup does not quantize billions of
    // weights. Both formats stream the same expert identities/addresses.
    const size_t seeds=std::min(ne,size_t(8));
    for(size_t e=0;e<ne;++e){
        uint8_t* p=raw.data()+e*native_bytes;
        if(e>=seeds){
            size_t from=e%seeds;
            std::memcpy(p,raw.data()+from*native_bytes,native_bytes);
            std::memcpy(q.data()+e*total,q.data()+from*total,total*sizeof(x::Block));
            std::memcpy(sc.data()+e*total,sc.data()+from*total,total*sizeof(uint16_t));
            continue;
        }for(size_t b=0;b<total;++b){uint16_t h=x::float_to_half((b%2?-1.f:1.f)*.01f);
            std::memcpy(p+b*bs,&h,2);for(size_t j=2;j<bs;++j)p[b*bs+j]=uint8_t(rng());}
        for(int role=0;role<3;++role){x::Shape sh=role==2?x::Shape{F,H}:x::Shape{H,F};size_t off=role*nb;
            check(x::repack_tq(type,p+off*bs,sh.n/128*bs,sh,q.data()+e*total+off,sc.data()+e*total+off,&weights),"repack");}
    }
    std::printf("unique_synthetic_experts=%zu\n",seeds);
    show_error("weights vs native TQ int16",weights);
    Act a(H,rng),h(F,rng);Out gu(F),dn(H),reference(F),single(F),refdn(H),singledn(H);
    auto mat=[&](size_t e,int role){size_t off=e*total+role*nb;return x::Matrix{q.data()+off,sc.data()+off,role==2?F:H,role==2?H:F};};
    // Compare separate linear projections; gate/up's nonlinear output is
    // exercised by the streaming arm and the standalone scalar test.
    tq_rows(TqIsa::avx2,type,raw.data(),H/128*bs,H,a.ptr,8,reference.p,0,F);
    tq_rows(TqIsa::avx2,type,raw.data()+2*nb*bs,F/128*bs,F,h.ptr,8,refdn.p,0,H);
    for(x::Isa isa:{x::Isa::avx2,x::Isa::avxvnni})if(x::supported(isa)){
        for(int t=0;t<8;++t){
            check(x::rows(isa,mat(0,0),a.views+t,1,single.p+t,0,F),"singleton gate");
            check(x::rows(isa,mat(0,2),h.views+t,1,singledn.p+t,0,H),"singleton down");
        }
        for(int m=1;m<=8;++m){
            check(x::rows(isa,mat(0,0),a.views,m,gu.p,0,F),"group gate");
            check(x::rows(isa,mat(0,2),h.views,m,dn.p,0,H),"group down");
            for(int t=0;t<m;++t){check(gu.v[t]==single.v[t],"gate M invariance");check(dn.v[t]==singledn.v[t],"down M invariance");}
        }
        x::Error err;for(int t=0;t<8;++t)for(int role=0;role<2;++role){
            const auto& v=role?dn.v[t]:gu.v[t];const auto& ref=role?refdn.v[t]:reference.v[t];
            for(size_t i=0;i<v.size();++i){double z=ref[i],y=v[i],d=z-y;err.ref2+=z*z;err.approx2+=y*y;err.cross+=z*y;err.err2+=d*d;err.maxabs=std::max(err.maxabs,std::abs(d));}}
        show_error(isa==x::Isa::avx2?"AVX2 dots vs native":"AVX-VNNI dots vs native",err);
    }
    std::printf("setup_seconds=%.3f\n",std::chrono::duration<double>(Clock::now()-setup).count());
    if(!mib)return 0;
    // Single thread, all three projections, fixed pre-quantized hidden input.
    // No routing, Hadamard, intermediate requantization or repack in timing.
    // Raw is PHYSICAL packed weight + scale bytes per wall second; Effective
    // is M * Raw. Original TQ-equivalent throughput is a separate metric.
    // Measure Gate+Up separately within each expert for direct comparison
    // with tq_gu_rows; total time also includes Down and timer overhead.
    for(int m:{1,4,6}){
        double base_us=0,base_gu_us=0;
        for(int arm=0;arm<3;++arm){
            x::Isa isa=arm==1?x::Isa::avx2:x::Isa::avxvnni;
            if(arm&&!x::supported(isa)){std::printf("IQ4 AVX-VNNI M=%d SKIP: CPUID unavailable\n",m);continue;}
            double sec=0,gu_sec=0,checksum=0;size_t count=0;
            do{
                auto start=Clock::now();
                for(size_t e=0;e<ne;++e){
                    const auto gu_start=Clock::now();
                    if(!arm){
                        auto* p=raw.data()+e*native_bytes;
                        tq_gu_rows(TqIsa::avx2,type,p,H/128*bs,nb*bs,H,a.ptr,m,gu.p,0,F);
                    }else check(x::gate_up(isa,mat(e,0),mat(e,1),a.views,m,gu.p,0,F),"gate/up");
                    gu_sec+=std::chrono::duration<double>(Clock::now()-gu_start).count();
                    if(!arm){
                        auto* p=raw.data()+e*native_bytes;
                        tq_rows(TqIsa::avx2,type,p+2*nb*bs,F/128*bs,F,h.ptr,m,dn.p,0,H);
                    }else check(x::rows(isa,mat(e,2),h.views,m,dn.p,0,H),"down");
                    checksum+=gu.v[0][0]+dn.v[0][0];
                }
                sec+=std::chrono::duration<double>(Clock::now()-start).count();count+=ne;
            }while(sec<seconds);
            const double raw_gbs=double(count)*double(total)*double(arm?66:bs)/sec/1e9;
            const double equiv_gbs=double(count)*double(native_bytes)/sec/1e9;
            const double expert_us=sec*1e6/double(count), gu_us=gu_sec*1e6/double(count);
            if(!arm){base_us=expert_us;base_gu_us=gu_us;}
            std::printf("%s M=%d | Raw Weight Read GB/s=%.3f | Token-Amortized Effective GB/s (M x Raw)=%.3f | TQ-equivalent GB/s=%.3f | expert_us=%.3f | gate_up_us=%.3f | speedup_vs_native_tq_gu_rows=%.3fx | speedup_vs_native_three_projection=%.3fx | checksum=%.8g\n",
                arm==0?"native AVX2":arm==1?"IQ4 AVX2":"IQ4 AVX-VNNI",m,raw_gbs,m*raw_gbs,equiv_gbs,expert_us,gu_us,base_gu_us/gu_us,base_us/expert_us,checksum/double(count));
        }
    }
}
