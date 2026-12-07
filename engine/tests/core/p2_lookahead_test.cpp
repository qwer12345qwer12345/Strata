#include "strata/core/p2_lookahead.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
using namespace strata::core;
static void check(bool ok) { if (!ok) std::abort(); }
int main() {
    LookaheadSlots s(2);
    std::array<bool,2> ready{};
    int misses = 0;
    auto query = [&](int i) { return ready[i]; };
    auto miss = [&] { ++misses; };
    const LookaheadKey a{1,2,5,7,64}, b{1,2,5,9,64}, c{1,3,4,7,64};
    check(s.reserve(a) == 0 && s.reserve(a) == -1 && s.reserve(b) == 1 && s.reserve(c) == -1);
    check(s.pending(query) == 2 && s.take(a,query) == -1);
    ready[0] = true;
    check(s.take({1,2,5,8,64},query) == -1);
    check(s.take({1,2,6,7,64},query) == -1);
    check(s.take({1,2,5,7,128},query) == -1);
    check(s.take({1,3,5,7,64},query) == -1);
    check(s.take(a,query) == 0 && s.take(a,query) == -1);
    std::thread reset([&] { s.request_reset(); }); reset.join();
    s.advance(1,3,query,miss);
    check(misses == 1 && s.reserve(c) == -1);
    ready[1] = true;
    check(s.take(b,query) == -1);
    s.advance(1,4,query,miss);
    check(misses == 1 && s.reserve(c) == 1);
    s.quarantine(1);
    s.advance(2,0,query,miss); // even a new epoch is not a completion certificate
    check(s.reserve({2,1,4,8,64}) == -1);
    s.finish(1,query,miss); // actual consumer completion only
    check(s.reserve({2,1,4,8,64}) == 0);
    // Simulate a graph consumer that still owns the slot while the dispatcher
    // sees later doorbells and a concurrent reset request. Only its completion
    // certificate permits finish(). The graph thread never mutates slot metadata.
    LookaheadSlots live(1);
    check(live.reserve(a)==0 && live.take(a,[](int){return true;})==0);
    std::atomic<bool> reading{false}, release{false}, completed{false};
    std::thread consumer([&] {
        reading.store(true,std::memory_order_release);
        live.request_reset();
        while (!release.load(std::memory_order_acquire)) std::this_thread::yield();
        completed.store(true,std::memory_order_release);
    });
    while (!reading.load(std::memory_order_acquire)) std::this_thread::yield();
    for (int i=3;i<64;++i) {
        live.advance(1,i,[](int){return true;},miss);
        check(!completed.load(std::memory_order_acquire) && live.reserve(c)==-1);
    }
    release.store(true,std::memory_order_release); consumer.join();
    check(completed.load(std::memory_order_acquire));
    live.finish(1,[](int){return true;},miss);
    check(live.reserve(c)==0);
    LookaheadSlots many(128);
    for (int i = 0; i < 128; ++i) {
        LookaheadKey k{3,i,i,0,64};
        check(many.reserve(k) == i && many.take(k,[](int){return true;}) == i);
        many.advance(3,i+1,[](int){return true;},miss);
    }
    check(many.reserve({3,128,128,0,64}) == -1);
    many.finish(3,[](int){return true;},miss);
    check(many.reserve({4,0,0,0,64}) == 0);
    std::int32_t res[]{-1,9,-1};
    check(lookahead_cold(res,0,3) && !lookahead_cold(res,1,3));
    res[0] = 4; check(!lookahead_cold(res,0,3));
    check(!lookahead_cold(res,-1,3) && !lookahead_cold(res,3,3));
    for (int t=1;t<=8;++t) check(lookahead_width(t,1));
    check(!lookahead_width(0,1) && !lookahead_width(9,1) && !lookahead_width(4,2));
    LookaheadHitGate gate; gate.configure(0.35,64);
    for (int i=0;i<16;++i) { ++gate.issued; gate.record(i<5); }
    check(!gate.allow() && gate.pauses==1 && gate.hits==5 && gate.misses==11);
    for (int i=0;i<63;++i) { gate.tick(); check(!gate.allow()); }
    gate.tick(); check(gate.allow());
    for (int i=0;i<32;++i) gate.record(true);
    check(gate.allow() && gate.pauses==1);
    for (int i=0;i<20;++i) { gate.record(false); check(gate.allow()); }
    gate.record(false); check(!gate.allow() && gate.pauses==2);
    for (std::size_t w : {1u,4u,19u,24u,65u}) {
        for (std::size_t mod : {0u,16u,63u}) {
            const std::size_t bytes=1200*1024+17, lines=(bytes+mod+63)/64;
            std::vector<int> seen(lines);
            for (std::size_t id=0;id<w;++id) {
                auto shard=prefetch_shard(bytes,mod,id,w,1024);
                check(shard.count<=1024);
                for (std::size_t i=0;i<shard.count;++i) {
                    auto line=shard.first+i;
                    check(line<lines && prefetch_offset(line,mod)<bytes && ++seen[line]==1);
                }
                check(lut_prefetch_shard(false,true,id,w).count==0);
                check(lut_prefetch_shard(true,false,id,w).count==0);
            }
            if (w==19 || w==24 || w==65)
                for (int count : seen) check(count==1);
        }
        std::size_t total=0;
        for (std::size_t id=0;id<w;++id) {
            auto shard=lut_prefetch_shard(true,true,id,w);
            check(shard.first==total); total+=shard.count;
        }
        check(total==4096);
    }
    std::size_t calls=0;
    bounded_spin_prefetch(1024,[&]{return calls<17;},[&](std::size_t off){check(off==calls++*64);});
    check(calls==17);
    bounded_spin_prefetch(1024,[]{return false;},[&](std::size_t){++calls;}); check(calls==17);
    std::puts("p2_lookahead_test: PASS");
}
