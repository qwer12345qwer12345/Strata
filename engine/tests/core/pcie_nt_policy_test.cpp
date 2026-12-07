#include "strata/core/pcie_nt_policy.hpp"
#include "strata/core/loop_slot_lifecycle.hpp"
#include "strata/core/inclusive_host.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstdio>
#include <vector>

using namespace strata::core;
static void check(bool ok) { if (!ok) std::abort(); }
int main() {
    // Exhaust every fixed-size placement over the same eligible set.
    constexpr std::array<int, 6> nt{1, 4, 2, 1, 4, 3};
    for (int m = 0; m <= 6; ++m) {
        PcieNtCandidate c[6]; bool chosen[6]{};
        for (int i = 0; i < 6; ++i) c[i] = {i, nt[i], 0};
        select_pcie_nt(c, 6, m, 0, chosen);
        int cpu = 0;
        for (int i = 0; i < 6; ++i) if (!chosen[i]) cpu += 2 + 3 * nt[i];
        for (unsigned mask = 0; mask < 64; ++mask) {
            int n = 0, other = 0;
            for (int i = 0; i < 6; ++i) {
                if (mask & (1u << i)) ++n; else other += 2 + 3 * nt[i];
            }
            if (n == m) {
                check(cpu <= other);
                check(std::max(cpu, 10 * m) <= std::max(other, 10 * m));
            }
        }
        if (m == 2) {
            check(chosen[1] && chosen[4]);
            check(cpu < (2 + 3 * 2) + (2 + 3 * 1) + (2 + 3 * 4) + (2 + 3 * 3));
        }
    }
    PcieNtCandidate tied[]{{4, 3, 2}, {0, 3, 2}, {3, 3, 4}, {2, 1, 99}};
    bool pick[5]{};
    select_pcie_nt(tied, 4, 2, 2, pick);
    check(pick[3] && pick[4] && !pick[0] && !pick[2]);
    bool threshold[5]{};
    select_pcie_nt(tied, 4, 4, 2, threshold);
    check(threshold[0] && threshold[3] && threshold[4] && !threshold[2]);
    // Physical-layer final-visit certificate is independent of the lane selection.
    struct Step { int layer, pass; };
    const std::vector<Step> steps{{0,0},{1,0},{2,0},{1,1},{2,1},{3,0}};
    LoopSlotLifecycle life;
    life.begin(steps, 4, 1, true);
    // Four layers, six experts per layer; expert 5 owns one unused slot per layer.
    std::array<int32_t,24> map; map.fill(-1);
    for (int l = 0; l < 4; ++l) map[6*l+5] = l;
    const auto initial = map;
    InclusiveSlotUpdates updates;
    for (std::size_t step = 0; step < steps.size(); ++step) {
        const int l = steps[step].layer;
        const bool safe = life.safe(step, l);
        check(safe == (step != 1 && step != 2));
        if (safe) {
            check(pick[3]);
            check(updates.reserve(map.data(), map.size(), {6*l+3, 6*l+5, l}));
            check(!updates.reserve(map.data(), map.size(), {6*l+4, 6*l+5, l}));
        }
        check(map == initial); // no publication before graph completion
    }
    std::vector<int32_t> dirty;
    check(updates.commit(map.data(), map.size(), dirty));
    check(updates.empty() && dirty.size() == 8);
    for (int l = 0; l < 4; ++l) check(map[6*l+3] == l && map[6*l+5] == -1);
    life.begin(steps, 4, 2, true); check(!life.safe(3,1));
    PcieNtStats s; s.add(1); s.add(3);
    check(s.experts == 2 && s.mean() == 2.0 && s.singleton_fraction() == 0.5);
    // Nonconstant GPU cost: CPU decreases, but the critical path can increase.
    check(std::max(2, 1 + 4) > std::max(4, 1 + 2));
    std::puts("pcie_nt_policy_test: PASS");
}
