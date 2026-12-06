#include "vnni_iq4.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace strata::kernels::cpu::iq4;
static void check(bool v,const char* msg){if(!v){std::fprintf(stderr,"FAIL: %s\n",msg);std::exit(1);}}
static constexpr int N=256,R=67,T=8;
struct Acts {
    std::vector<int8_t> q[T];std::vector<float>d[T];std::vector<int32_t>c[T];ActView a[T];
    explicit Acts(int n){std::mt19937 gen(77);for(int t=0;t<T;++t){q[t].resize(n);d[t].resize(n/32);c[t].resize(n/32);std::vector<uint8_t> raw(size_t(n/32)*34);
        for(int k=0;k<n/32;++k){auto h=float_to_half(0.001f*(1+(k+3*t)%17));std::memcpy(raw.data()+34*k,&h,2);
            for(int j=0;j<32;++j)raw[34*k+2+j]=uint8_t(t==0?127:t==1?128:gen());}
        prepare_act(raw.data(),n,q[t].data(),d[t].data(),c[t].data());a[t]={q[t].data(),d[t].data(),c[t].data()};}}
};
static float scalar(Matrix mat,int r,const ActView& a){float acc[4]={};for(int i=0;i<mat.n/128;++i){size_t off=size_t(r)*(mat.n/128)+i;const auto& b=mat.q[off];float s=half_to_float(mat.scale[off]);
    for(int k=0;k<4;++k){int32_t sum=0;for(int j=0;j<32;++j){unsigned v=(b.q[(k/2)*32+j]>>(4*(k%2)))&15;sum+=code[v]*a.q[128*i+32*k+j];}
        acc[k]=std::fma(float(sum),s*a.d[4*i+k],acc[k]);}}return (acc[0]+acc[1])+(acc[2]+acc[3]);}
// Exact int16 fixtures independently decoded from the pinned repository's
// tq_lut_f16, hash and circular state rule. Not a call to native tq_rows().
static const int16_t fixture6[128]={-8172,-6796,442,-3780,2886,4504,-4964,1463,-12400,8648,-20944,6420,-4112,7312,1243,-374,24416,-1377,-11496,-8108,-2598,788,8084,3730,-5640,-13192,-1832,-3246,10256,-8728,1094,3062,-1279,13560,185,2960,2494,-2368,6136,-3356,9608,5088,14992,3544,2194,7180,-6332,7508,2234,1791,1256,-12792,-9488,6824,-1929,3250,-2856,-13,655,2074,12016,-5724,-4576,-460,-4056,9944,-10528,-11208,286,11952,2720,26688,2746,-8928,-11496,-8108,-4568,-14568,-5968,1053,11816,-143,3410,17344,7940,11744,25424,-10304,-5844,3276,2400,-1858,-5840,-10112,1165,-2968,-8048,-17968,-10952,13120,518,-2252,-3492,8120,-4752,-972,-7088,-5008,-2308,2434,-457,-4624,16944,-13768,-583,435,5452,3544,6720,-6008,7964,-7576,948,2488,2738,8752,-1403,-12152};
static const int16_t fixture7[128]={-11712,6080,204,5256,9056,-232,1302,5264,-2214,2872,-5,-5388,6436,18208,-8116,6692,-5800,4884,-7316,18016,7676,8160,-14696,668,-3002,-7660,-3810,5544,10048,7744,3660,3928,-14576,3612,-6304,10304,1080,148,-9984,11104,4684,-6964,-9944,1446,-756,5756,-3766,3074,2384,4312,4432,13720,-2818,-3108,8288,9624,-8148,-7676,13,4492,-4532,-3106,2978,16000,-1291,-1522,4556,-4808,-1405,-7524,20080,-6192,-6840,3198,-5080,359,8384,-132,7348,-296,-1518,-4776,2444,10256,-15184,6704,2008,3142,-2814,18112,5932,2034,14136,-2372,-7964,2037,-17248,-401,1442,5900,1008,-1491,14736,7016,-2204,-1919,6828,-4160,-6824,-3838,12912,-14160,-11840,44,7744,2252,8400,8704,-4540,4090,568,4352,14072,11160,-5844,3276,-7100,4220};
static void report(const char* name,Error e){double cos=e.cross/std::sqrt(e.ref2*e.approx2),rel=std::sqrt(e.err2/e.ref2);std::printf("%s cosine=%.9f rel_L2=%.9f max_abs=%.9f\n",name,cos,rel,e.maxabs);check(cos>0.99&&rel<0.13,"weight quality gate");}
int main(int argc,char** argv){
    if(!supported(Isa::avx2)){std::puts("SKIP: AVX2 unavailable");return 77;}
    for(unsigned i=0;i<65536;++i){auto h=uint16_t(i);if((h&0x7c00)!=0x7c00)check(float_to_half(half_to_float(h))==h,"half exhaustive roundtrip");}
    std::vector<Block> b(R*N/128),u(b.size());std::vector<uint16_t>s(b.size()),us(b.size());Error e6,e7,eg;Block fb;uint16_t fs;
    check(encode(fixture6,0.02f,fb,fs,&e6),"fixture6");report("TQK6 fixture",e6);
    check(encode(fixture7,-0.02f,fb,fs,&e7),"fixture7");report("TQK7 fixture",e7);
    std::mt19937 gen(12345);std::normal_distribution<double> nd(0,8192);
    for(size_t i=0;i<b.size();++i){int16_t w[128];for(auto& x:w)x=int16_t(std::clamp(nd(gen),-32768.,32767.));check(encode(w,(i%2?-1:1)*0.04f,b[i],s[i],&eg),"Gaussian encode");for(auto& x:w)x=int16_t(std::clamp(nd(gen),-32768.,32767.));check(encode(w,0.03f,u[i],us[i]),"up encode");}
    report("Gaussian",eg);
    // Force extrema on rows 0 and 1, testing both -128 and +127 activation,
    // the case which would saturate an unmodified vpmaddubsw fallback.
    for(int k=0;k<2;++k){std::memset(b[k].q,0xff,64);s[k]=float_to_half(0.001f);}
    for(int k=2;k<4;++k){std::memset(b[k].q,0,64);s[k]=float_to_half(0.001f);}
    Matrix g{b.data(),s.data(),N,R},up{u.data(),us.data(),N,R};Acts acts(N);float out[T][R],single[T][R];float* op[T];for(int t=0;t<T;++t)op[t]=out[t];
    for(Isa isa:{Isa::avx2,Isa::avxvnni}){if(!supported(isa)){std::puts("AVX-VNNI execution unavailable (CPUID)");continue;}
        for(int t=0;t<T;++t){float* p[]={single[t]};check(rows(isa,g,acts.a+t,1,p,0,R),"singleton");}
        for(int m=1;m<=T;++m){check(rows(isa,g,acts.a,m,op,0,R),"rows");for(int t=0;t<m;++t)for(int r=0;r<R;++r){float ref=scalar(g,r,acts.a[t]);check(out[t][r]==ref,"SIMD scalar exact");check(out[t][r]==single[t][r],"M invariant");}
            check(gate_up(isa,g,up,acts.a,m,op,0,R),"gate/up");for(int t=0;t<m;++t)for(int r=0;r<R;++r){float z=scalar(g,r,acts.a[t]),v=scalar(up,r,acts.a[t]);check(out[t][r]==(z/(1.f+std::exp(-z)))*v,"gate/up exact");}}
        std::printf("%s: M=1..8 row and gate/up exact, int8 extrema passed\n",isa==Isa::avx2?"AVX2":"AVX-VNNI");}
    if(argc>1){int mib=std::atoi(argv[1]);check(mib>=1&&mib<=1024,"MiB range");constexpr int width=2560,rows_per=640;size_t blocks=size_t(width/128)*rows_per;size_t ne=(size_t(mib)*1024*1024+blocks*66-1)/(blocks*66);
        std::vector<Block> data(ne*blocks);std::vector<uint16_t> scales(ne*blocks,float_to_half(.0005f));for(auto& v:data)for(auto& x:v.q)x=uint8_t(gen());Acts ac(width);std::vector<float> res[T];float* outp[T];for(int t=0;t<T;++t){res[t].resize(rows_per);outp[t]=res[t].data();}
        for(Isa isa:{Isa::avx2,Isa::avxvnni})if(supported(isa))for(int m:{1,4}){double sec=0,chk=0;size_t count=0;do{auto start=std::chrono::steady_clock::now();for(size_t i=0;i<ne;++i){check(rows(isa,{data.data()+i*blocks,scales.data()+i*blocks,width,rows_per},ac.a,m,outp,0,rows_per),"bench");chk+=res[0][0];}sec+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();count+=ne;}while(sec<0.5);
            std::printf("IQ4-only synthetic stream %s M=%d physical_MiB=%.2f TQK6_equiv_GB/s=%.3f TQK7_equiv_GB/s=%.3f projection_us=%.3f checksum=%.5f\n",isa==Isa::avx2?"AVX2":"AVX-VNNI",m,ne*blocks*66/1048576.,count*blocks*26/sec/1e9,count*blocks*30/sec/1e9,sec*1e6/count,chk);}}
    std::puts("PASS");
}
