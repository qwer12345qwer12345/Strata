#include "strata/spec/adapt_spec.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
int main() {
    strata::spec::ColdExpertStats cold;
    const std::array<std::int32_t,8> ids{0,0,1,2,2,3,4,-1};
    const std::array<std::int32_t,8> kinds{-1,-1,0,1,1,2,-2,-1};
    cold.record(ids,kinds,5,100);
    assert(cold.entries==4 && cold.unique==2 && cold.bytes==200 && cold.pcie_bytes==100);
    cold.record(ids,kinds,5,50);
    assert(cold.entries==8 && cold.unique==4 && cold.bytes==300 && cold.pcie_bytes==150);
    cold.note_dma(2,100);
    cold.note_dma(1,50);
    assert(cold.dma_requested_bytes==250);
    cold.reset();
    assert(cold.entries==0 && cold.unique==0 && cold.bytes==0 && cold.pcie_bytes==0 && cold.dma_requested_bytes==0);
    strata::spec::AdaptSpec c;
    assert(c.choose(0)==1 && c.choose(1)==1 && c.choose(8)==2);
    assert(!c.observe({2,2,10,1,2,1},6));
    assert(!c.observe({2,1,std::numeric_limits<double>::infinity(),1,2,1},6));
    assert(!c.observe({2,1,10,1,1,2},6));
    assert(std::abs(c.reuse({2,1,10,4096,8,2})-0.75)<1e-12);
    for(int j=0;j<16;++j) assert(c.observe({2,1,10,4096,8,2},6));
    assert(c.choose(6)==3);
    for(int j=0;j<3;++j) assert(c.observe({3,2,6,4096,12,2},6));
    assert(c.choose(6)==3);
    assert(c.choose(2)==2);
    strata::spec::AdaptSpec clipped;
    for(int j=0;j<16;++j) assert(clipped.observe({2,1,10,4096,8,2},6));
    assert(clipped.choose(6)==3);
    assert(!clipped.observe({1,0,10,4096,2,2},6)); // confidence clipped trial
    assert(clipped.choose(6)==2);
    std::cout << "AdaptSpec policy prototype: PASS\n";
}
