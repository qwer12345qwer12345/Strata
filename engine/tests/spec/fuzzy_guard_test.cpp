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
