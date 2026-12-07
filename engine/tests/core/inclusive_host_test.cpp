#include "strata/core/inclusive_host.hpp"
#include <cassert>
#include <cstdio>
using namespace strata::core;
int main() {
    assert(inclusive_host_complete({0,4,8,16},{4,8},2,24));
    assert(!inclusive_host_complete({0,4,8,15},{4,8},2,24));
    assert(!inclusive_host_complete({0,4,8,16},{4,8},2,23));
    assert(!inclusive_host_complete({0,4,8},{4,8},2,24));
    InclusiveSlotUpdates u;
    std::int32_t map[] = {0,-1,1,-1};
    std::vector<std::int32_t> dirty;
    assert(u.reserve(map,4,{1,0,0}));
    assert(map[0]==0 && map[1]==-1);
    assert(!u.reserve(map,4,{3,0,0}));
    assert(!u.reserve(map,4,{1,2,1}));
    assert(u.reserve(map,4,{3,2,1}));
    map[2]=-1;
    assert(!u.commit(map,4,dirty));
    assert(map[0]==0 && map[1]==-1 && dirty.empty());
    map[2]=1;
    assert(u.commit(map,4,dirty) && u.empty());
    assert(map[0]==-1 && map[1]==0 && map[2]==-1 && map[3]==1 && dirty.size()==4);
    std::puts("inclusive_host_test: PASS");
}
