#include "strata/spec/adapt_spec.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
int main() {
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
    std::cout << "AdaptSpec policy prototype: PASS\n";
}
