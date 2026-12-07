#include "strata/spec/fuzzy_guard.hpp"
#include <cassert>
#include <iostream>
#include <limits>
int main(int argc, char** argv) {
    assert(argc == 5);
    strata::spec::FuzzyGuard g;
    assert(g.load(argv[1], 18));
    assert(g.allows(0,1));
    assert(g.allows(2,3));
    assert(!g.allows(2,3,false));
    assert(!g.allows(1,2));
    for (int i=4;i<18;++i) assert(!g.allows(0,i) && !g.allows(2,i));
    assert(!g.allows(-1,1) && !g.allows(0,18) && !g.allows(0,0));
    // Same emitted prefix as the verified input rows after a fuzzy accept;
    // exact / blocked / cross-category mismatches must not read logits.
    std::vector<float> scratch;
    int reads = 0;
    const auto blocked = [](int){ return false; };
    const auto read = [&](int, float* dst) {
        ++reads;
        std::fill_n(dst,18,-4.0f); dst[0]=1.0f; dst[1]=0.95f;
        return true;
    };
    const std::array<std::int32_t,4> window{7,1,2,3};
    std::array<std::int32_t,4> out{0,2,3,0};
    assert(strata::spec::fuzzy_extend_prefix(g,true,18,window,out,0,scratch,read,blocked)==3);
    assert(reads==1 && out[0]==window[1] && out[1]==window[2] && out[2]==window[3]);
    assert(strata::spec::fuzzy_extend_prefix(g,true,18,window,out,3,scratch,read,blocked)==3 && reads==1);
    out={4,2,3,0};
    assert(strata::spec::fuzzy_extend_prefix(g,true,18,window,out,0,scratch,read,blocked)==0 && reads==1);
    out={0,2,3,0};
    assert(strata::spec::fuzzy_extend_prefix(g,true,18,window,out,0,scratch,read,[](int id){return id==0;})==0 && reads==1);
    assert(!g.load(argv[1], 17));
    assert(!g.allows(0,1));
    for (int i=2;i<5;++i) assert(!g.load(argv[i],18));
    const std::array<float,3> near{1.0f,0.95f,-1.0f}, far{1.0f,0.5f,-1.0f},
      nan{1.0f,0.95f,std::numeric_limits<float>::quiet_NaN()}, rank{1.0f,0.95f,0.99f};
    assert(strata::spec::fuzzy_logits_accept(near,1,0));
    assert(!strata::spec::fuzzy_logits_accept(far,1,0));
    assert(!strata::spec::fuzzy_logits_accept(nan,1,0));
    assert(!strata::spec::fuzzy_logits_accept(rank,1,0));
    assert(!strata::spec::fuzzy_logits_accept(near,0,1));
    assert(!strata::spec::fuzzy_logits_accept(near,1,0,{2,0.1,0.4}));
    std::cout << "STFUZ002 cross-language guard and logits predicate: PASS\n";
}
