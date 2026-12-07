#include "strata/core/p2_cache_policy.hpp"
#include "strata/core/fetch_dampener.hpp"
#include "strata/core/inclusive_host.hpp"
#include "strata/core/loop_slot_lifecycle.hpp"
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace strata::core;
static void check(bool ok) { if (!ok) std::abort(); }
struct Step { int layer, pass; };
int main() {
    check(!p2_fraction(nullptr, 0, 1) && !p2_fraction("nan", 0, 1) && !p2_fraction("0.8junk", 0, 1));
    check(p2_fraction("-1", 0, 1) == 0 && p2_fraction("2", 0, 1) == 1);
    float a = 10, b = 10;
    const auto decay = p2_fraction("0.85", 0, 1);
    check(decay.has_value());
    for (int i = 1; i <= 8; ++i) {
        a *= 0.70f; b *= static_cast<float>(*decay);
        check(std::abs(b - 10 * std::pow(0.85, i)) < 1e-5 && b > a);
    }
    std::puts("decay curve and parsing: PASS");
    check(p2_pcie_share(20, 60, .95, false, true) == .25);
    check(p2_pcie_share(20, 60, .95, true, false) == .25);
    check(p2_pcie_share(20, 60, .95, true, true) == .40);
    check(p2_pcie_share(20, 60, .35, true, true) == .35);
    std::puts("inclusive PCIe share and fallback: PASS");
    FetchDampenerConfig cfg; cfg.on = true; cfg.swaps = 4; cfg.bytes = 8; cfg.syncs = 1; cfg.warmup_windows = 2;
    FetchDampener d; d.configure(4, cfg); d.begin(10); d.observe(0); d.observe(0);
    check(d.relaxed() && d.candidate(0));
    for (int i = 0; i < 32; ++i) check(d.reserve(1, false, false));
    check(!d.reserve(1, false, false));
    d.observe_residency(true); d.begin(11); check(d.relaxed());
    d.observe_residency(true); d.begin(12); check(!d.relaxed());
    d.observe(1); d.observe(1); check(!d.candidate(1));
    for (int i = 0; i < 4; ++i) check(d.reserve(1, false, false));
    check(!d.reserve(1, false, false));
    d.observe_residency(false); d.begin(13); check(d.relaxed());
    check(d.reserve(2, true, true) && !d.reserve(1, true, true));
    d.observe_residency(true); d.begin(14); check(!d.relaxed());
    cfg.warmup_windows = 0; d.configure(4, cfg); d.begin(1); d.observe(0); d.observe(0);
    check(!d.relaxed() && !d.candidate(0)); d.begin(2); d.observe(0); check(d.candidate(0));
    std::puts("warmup, recovery, steady budgets and same-window evidence: PASS");
    LoopSlotLifecycle life; const std::vector<Step> steps{{0,0},{1,0},{0,1},{1,1}};
    life.begin(steps, 2, 1, true);
    check(!life.safe(0,0) && !life.safe(1,1) && life.safe(2,0) && life.safe(3,1));
    std::int32_t map[] = {3,-1}; InclusiveSlotUpdates updates; std::vector<std::int32_t> dirty;
    check(life.safe(2,0) && updates.reserve(map, 2, {1,0,3}));
    check(map[0] == 3 && map[1] == -1 && !updates.reserve(map, 2, {1,0,3}));
    check(updates.commit(map, 2, dirty) && map[0] == -1 && map[1] == 3 && dirty.size() == 2 && updates.empty());
    life.begin(steps, 2, 2, true); check(!life.safe(2,0));
    std::puts("T=2 final visit and deferred slot map: PASS");
}
