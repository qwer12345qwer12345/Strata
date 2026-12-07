#include "strata/core/loop_slot_lifecycle.hpp"
#include <cassert>
#include <cstdio>
#include <vector>
using strata::core::LoopSlotLifecycle;
struct Step { int layer, pass; };
int main() {
    LoopSlotLifecycle l;
    const std::vector<Step> plan{{0,0},{1,0},{2,0},{1,1},{2,1},{3,0}};
    l.begin(plan, 4, 1, true);
    assert(l.safe(0,0) && !l.safe(1,1) && !l.safe(2,2));
    assert(l.safe(3,1) && l.safe(4,2) && l.safe(5,3));
    assert(!l.safe(3,2) && !l.safe(6,3) && !l.safe(0,-1));
    l.begin(plan, 4, 2, true); assert(!l.safe(3,1));
    l.begin(plan, 4, 1, false); assert(!l.safe(3,1));
    l.begin(plan, 2, 1, true); assert(!l.safe(3,1));
    std::puts("loop_slot_lifecycle_test: PASS");
}
