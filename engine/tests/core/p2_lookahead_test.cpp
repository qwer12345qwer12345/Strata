#include "strata/core/p2_lookahead.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <thread>
using namespace strata::core;
static void check(bool ok) { if (!ok) std::abort(); }
int main() {
    LookaheadSlots<2> s;
    std::array<bool,2> ready{};
    auto query = [&](int i) { return ready[i]; };
    const LookaheadKey a{1,2,5,7,64}, b{1,2,5,9,64}, c{1,3,4,7,64};
    check(s.reserve(a) == 0);
    check(s.reserve(a) == -1);
    check(s.reserve(b) == 1);
    check(s.reserve(c) == -1);
    check(s.take(a,query) == -1); // pending transfer: fallback
    ready[0] = true;
    check(s.take({1,2,5,8,64},query) == -1); // wrong expert
    check(s.take({1,2,6,7,64},query) == -1); // wrong layer
    check(s.take({1,2,5,7,128},query) == -1); // wrong bytes
    check(s.take({1,3,5,7,64},query) == -1); // wrong visit
    check(s.take(a,query) == 0);
    check(s.take(a,query) == -1);
    std::thread reset([&] { s.request_reset(); });
    reset.join();
    s.advance(1,2,query); // claimed slot still live, pending copy still in flight
    check(s.reserve(c) == -1);
    ready[1] = true;
    check(s.take(b,query) == -1); // reset invalidates speculative key
    s.advance(1,3,query); // next doorbell retires claimed; event retires unused copy
    check(s.reserve(c) == 0);
    s.quarantine(0);
    s.advance(2,0,query);
    check(s.reserve({2,1,4,8,64}) == 1); // failed event never reused
    std::size_t calls = 0;
    bounded_spin_prefetch(4096, [] { return true; }, [&](std::size_t off) { check(off == calls++ * 64); });
    check(calls == 4096);
    calls = 0;
    bounded_spin_prefetch(4096, [&] { return calls < 17; }, [&](std::size_t) { ++calls; });
    check(calls == 17);
    calls = 0;
    bounded_spin_prefetch(4096, [] { return false; }, [&](std::size_t) { ++calls; });
    check(calls == 0);
    std::puts("p2_lookahead_test: PASS");
}
