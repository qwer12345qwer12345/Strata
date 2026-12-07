#include "strata/core/p2_cache_policy.hpp"
#include "strata/core/adapt_coverage_rules.hpp"
#include "strata/core/fetch_dampener.hpp"
#include "strata/core/inclusive_host.hpp"
#include "strata/core/loop_slot_lifecycle.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace strata::core;
static void check(bool ok) { if (!ok) std::abort(); }
static bool near(double a, double b) { return std::abs(a-b) < 1e-10; }
struct Step { int layer, pass; };
int main() {
    check(!p2_fraction(nullptr, 0, 1) && !p2_fraction("nan", 0, 1) && !p2_fraction("0.8junk", 0, 1));
    check(p2_fraction("-1", 0, 1) == 0 && p2_fraction("2", 0, 1) == 1);
    const auto decay = p2_fraction("0.85", 0, 1); check(decay.has_value());
    constexpr double pairs=48*384;
    check(!adapt_mid_coverage_applies(2240/pairs,nullptr,true));
    check(!adapt_mid_coverage_applies(2764/pairs,nullptr,true));
    check(adapt_mid_coverage_applies(2765/pairs,nullptr,true));
    check(adapt_mid_coverage_applies(2867/pairs,nullptr,true));
    check(!adapt_mid_coverage_applies(2867/pairs,"0",true));
    std::puts("production coverage boundary 2764/2765: PASS");
    std::vector<Step> steps;
    for (int l=0; l<32; ++l) steps.push_back({l,0});
    for (int l=16; l<32; ++l) steps.push_back({l,1});
    for (int l=32; l<48; ++l) steps.push_back({l,0});
    std::vector<float> heat(48*384, 10), routes(48*384, 0);
    for (int window=0; window<8; ++window) {
        for (const auto& step: steps) routes[step.layer*384] += 1;
        p2_decay_usage(heat, static_cast<float>(*decay));
        p2_decay_usage(routes, static_cast<float>(*decay));
        for (float v: heat) check(v == heat.front());
        check(std::abs(heat.front() - 10 * std::pow(*decay, window+1)) < 1e-5);
        check(routes[16*384] == 2 * routes[0] && routes[47*384] == routes[0]);
    }
    std::puts("48-layer T=2 equal decay and actual dual-pass routing: PASS");
    check(near(p2_balance(4,6,2), .4));
    check(near(p2_balance(4,6,0), .6));
    check(p2_balance(4,6,7) == 0);
    const auto latency = [](double s) { return std::max(4*s+2, 6*(1-s)); };
    for (int i=0; i<=1000; ++i) check(latency(.4) <= latency(i/1000.0)+1e-12);
    check(p2_link_scale(7,1.15,7.5,true) == 7.5/7);
    check(p2_link_scale(7,1.15,7.5,false) == 1);
    check(p2_link_scale(7,1.15,0,true) == 1);
    check(p2_link_scale(7,1.15,6,true) == 1);
    check(p2_pcie_share(7,20,.95,1) == .25);
    check(std::abs(p2_pcie_share(7,20,.95,1.000001)-.25) < 1e-6);
    check(p2_pcie_share(7,20,.95,1.10) > p2_pcie_share(7,20,.95,1.05));
    check(p2_pcie_share(7,20,.25,1.10) == .25);
    std::puts("continuous PCIe balance, neutral rounding and physical cap: PASS");
    P2Warmup w; w.reset({2,1,16,.04,.01});
    w.begin(); w.observe(1,1); w.observe(0,99); w.complete();
    check(near(w.fast(), .01) && near(w.slow(), .01));
    w.begin(); w.observe(100,100); w.begin(); // incomplete window discarded
    check(near(w.fast(), .01));
    for (std::uint64_t baseline: {72,85}) {
        w.reset({2,1,16,.04,.01});
        for (int i=0; i<2; ++i) { w.begin(); check(w.relaxed()); w.observe(baseline,100); w.complete(); }
        w.begin(); check(!w.relaxed()); w.observe(baseline-10,100); w.complete();
        w.begin(); check(w.relaxed());
        for (int i=0; i<200; ++i) { w.observe(baseline,100); w.complete(); w.begin(); }
        check(!w.relaxed());
    }
    std::puts("routed-entry weighted EMA, aborted window and domain shifts: PASS");
    constexpr std::uint64_t blob = 1310720;
    check(p2_background_bytes(5, 524.288) == 2*blob);
    FetchDampenerConfig cfg; cfg.on=true; cfg.recovery={2,1,16,.04,.01};
    cfg.steady_slots=2; cfg.background_bytes=2*blob;
    FetchDampener d; d.configure(48*384,cfg); d.begin(1); d.observe(0); d.observe(0);
    check(d.relaxed() && d.candidate(0));
    d.admitted(0,1); d.observe(1);
    check(d.evictable(0) && d.candidate(1) && d.victim(0,3,true)==3);
    for (int i=0; i<10; ++i) check(d.reserve(blob,false,false,true));
    check(d.reserve(blob,false,false) && d.reserve(blob,false,false) && !d.reserve(blob,false,false));
    check(!d.reserve(blob,true,true));
    d.observe_counts(72,100); d.complete(1); d.complete(1); d.begin(2);
    check(d.relaxed()); d.observe_counts(72,100); d.complete(2); d.begin(3); check(!d.relaxed());
    check(!d.evictable(0) && !d.candidate(1) && d.victim(0,3,true)>3);
    check(d.reserve(blob,false,false,true) && d.reserve(blob,false,false,true) && !d.reserve(blob,false,false,true));
    d.observe_counts(62,100); d.complete(3); d.begin(4); check(d.relaxed());
    cfg.recovery={}; d.configure(4,cfg); d.begin(1); d.observe(0); d.observe(0); check(!d.candidate(0));
    d.begin(2); d.observe(0); check(d.candidate(0));
    for (int i=0; i<4; ++i) check(d.reserve(blob,false,false,true));
    check(!d.reserve(blob,false,false,true));
    std::puts("direct promotion vs incremental H2D and legacy dampener: PASS");
    LoopSlotLifecycle life; life.begin(steps,48,1,true);
    for (std::size_t i=0; i<steps.size(); ++i) {
        const auto step=steps[i];
        check(life.safe(i,step.layer) == !(step.pass==0 && step.layer>=16 && step.layer<32));
    }
    std::int32_t map[]={3,-1}; InclusiveSlotUpdates updates; std::vector<std::int32_t> dirty;
    check(life.safe(32,16) && updates.reserve(map,2,{1,0,3}));
    check(map[0]==3 && map[1]==-1 && !updates.reserve(map,2,{1,0,3}));
    check(updates.commit(map,2,dirty) && map[0]==-1 && map[1]==3 && dirty.size()==2 && updates.empty());
    life.begin(steps,48,2,true); check(!life.safe(32,16));
    std::puts("T=2 final physical visit and deferred slot map: PASS");
}
