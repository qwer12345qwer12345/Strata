#include "strata/core/fetch_dampener.hpp"
#include <cassert>
#include <cstdio>
using namespace strata::core;
int main() {
    FetchDampenerConfig c; c.on=true; c.swaps=4; c.bytes=8; c.syncs=1;
    FetchDampener d; d.configure(4,c);
    d.begin(1); d.observe(0); d.observe(0); assert(!d.candidate(0));
    d.begin(2); d.observe(0); assert(d.candidate(0));
    assert(d.victim(1,0,true)>d.victim(1,0,false));
    assert(d.reserve(2,true,true)); assert(!d.reserve(1,true,true));
    assert(d.reserve(2,true,false)); assert(!d.reserve(1,false,false));
    d.admitted(0,1); assert(!d.evictable(0));
    d.begin(3); d.observe(1); d.begin(4); d.observe(1); assert(!d.candidate(1));
    d.begin(11); d.observe(1); assert(d.candidate(1)); assert(!d.evictable(0));
    d.begin(19); assert(d.evictable(0));
    d.begin(20); assert(!d.candidate(1));
    for (int i=0;i<4;++i) assert(d.reserve(1,false,false));
    assert(!d.reserve(1,false,false));
    c.on=false; d.configure(4,c); assert(d.candidate(0) && d.evictable(0) && d.reserve(100,true,true));
    assert(FetchDampenerConfig{}.swaps==4 && FetchDampenerConfig{}.bytes==8388608);
    std::puts("fetch_dampener_test: PASS");
}
