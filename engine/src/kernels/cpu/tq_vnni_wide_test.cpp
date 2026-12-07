// Standalone native TQ2_T dispatch parity and row benchmark (no model required).
#include "strata/kernels/cpu/tq_cpu.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace strata::kernels::cpu;
using namespace strata::kernels::cpu::tq_detail;
int main(int argc, char** argv) {
    if (!cpu_avx2_ok() || !cpu_avxvnni_ok()) { std::puts("SKIP: AVX-VNNI required"); return 77; }
    // Environment switches are cached: baseline and candidate run in separate processes.
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    const bool dump = argc > 2 && std::strcmp(argv[1], "--dump") == 0;
    std::FILE* file = dump ? std::fopen(argv[2], "wb") : nullptr;
    if (dump && !file) return 2;
    const int rows = bench ? 32768 : 7;
    const int16_t* tab = tq_state_table();
    static TqAct act[6];
    const TqAct* a[6];
    uint32_t seed=42;
    auto rnd=[&](){seed=1664525u*seed+1013904223u;return seed>>8;};
    for(int t=0;t<6;++t) {
        a[t]=&act[t];
        for(auto& q:act[t].q) q=(int)(rnd()%255)-127;
        for(auto& d:act[t].d) d=(rnd()%100+1)*0.001f;
    }
    for(int n : {128,256,384,2560,5120}) {
        if(bench && n!=2560) continue;
        const size_t rb=34*(n/128)+3;
        std::vector<uint8_t> w(rb*rows);
        for(auto& b:w) b=(uint8_t)rnd();
        for(int r=0;r<rows;++r) for(int i=0;i<n/128;++i) {
            w[r*rb+34*i]=0x66; w[r*rb+34*i+1]=(r&1)?0xae:0x2e;
        }
        std::vector<float> x(6*rows), y(6*rows);
        float* xp[6]; float* yp[6];
        for(int t=0;t<6;++t){xp[t]=x.data()+t*rows;yp[t]=y.data()+t*rows;}
        for(int nt:{1,2,3,4,6}) {
            for(int r0:{0,1}) for(int r1:{rows-1,rows}) {
                std::memset(x.data(),0x5a,x.size()*sizeof(float));
                std::memset(y.data(),0x5a,y.size()*sizeof(float));
                tq_rows_scalar(8,tab,w.data(),rb,n,a,nt,xp,r0,r1);
                tq_rows_avx2(8,tab,w.data(),rb,n,a,nt,yp,r0,r1);
                if(std::memcmp(x.data(),y.data(),x.size()*sizeof(float))) {
                    std::fprintf(stderr,"Mismatch n=%d nt=%d rows=[%d,%d)\n",n,nt,r0,r1); return 1;
                }
            }
            if (file && std::fwrite(y.data(), sizeof(float), y.size(), file) != y.size()) { std::fclose(file); return 2; }
            if(bench) {
                for(int j=0;j<2;++j) tq_rows_avx2(8,tab,w.data(),rb,n,a,nt,yp,0,rows);
                auto start=std::chrono::steady_clock::now();
                for(int j=0;j<5;++j) tq_rows_avx2(8,tab,w.data(),rb,n,a,nt,yp,0,rows);
                double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
                std::printf("nt=%d ns/block=%.3f weight GB/s=%.3f\n",nt,sec*1e9/(5.0*rows*(n/128)),5.0*rows*(n/128)*34/sec/1e9);
            }
        }
    }
    if (file && std::fclose(file)) return 2;
    std::puts("TQ2_T scalar/dispatch memcmp PASS"); return 0;
}
