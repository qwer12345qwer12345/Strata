#pragma once
#include <cstdint>

namespace strata::core {
// Only eligible cold experts enter the policy. index is the original distinct[] position.
struct PcieNtCandidate {
    int index;
    int nt;
    float heat;
};
// Allocation-free stable insertion sort. A NaN heat is not useful for ranking;
// the caller supplies a finite heat or zero. Equal keys retain routing order.
inline void select_pcie_nt(PcieNtCandidate* candidates, int count, int limit,
                           int min_nt, bool* selected) noexcept {
    for (int i = 1; i < count; ++i) {
        const auto x = candidates[i];
        int j = i;
        while (j > 0 && (x.nt > candidates[j - 1].nt ||
                         (x.nt == candidates[j - 1].nt && x.heat > candidates[j - 1].heat))) {
            candidates[j] = candidates[j - 1];
            --j;
        }
        candidates[j] = x;
    }
    for (int i = 0; i < count && i < limit; ++i) {
        if (candidates[i].nt < min_nt) break;
        selected[candidates[i].index] = true;
    }
}
struct PcieNtStats {
    std::uint64_t experts = 0, entries = 0, singles = 0;
    void add(int nt) noexcept {
        ++experts;
        entries += static_cast<std::uint64_t>(nt);
        singles += nt == 1;
    }
    double mean() const noexcept { return experts ? double(entries) / double(experts) : 0.0; }
    double singleton_fraction() const noexcept { return experts ? double(singles) / double(experts) : 0.0; }
};
} // namespace strata::core
