#pragma once

// Deterministic host reference for P2; not wired into production dispatch.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <span>
#include <vector>

namespace strata::core::p2 {
struct PriorConfig {
    bool enabled = false;
    std::size_t protect_top = 2;
    std::size_t candidate_window = 0;
    std::size_t max_swaps = 0;
    double margin_max = 0;
    double removed_mass_max = 0; // fraction of original selected mass, bounds L1 by 2x
};
struct MissConfig {
    bool enabled = false;
    std::size_t min_keep = 0;
    double mass = 1;
    double max_w = 0;
    std::size_t max_drop = 0;
};
struct PriorStats {
    std::size_t swaps = 0, margin_blocked = 0, anchor_blocked = 0, budget_blocked = 0;
    std::size_t hits_before = 0, hits_after = 0;
    double gap_sum = 0, removed_mass = 0, mass_loss = 0;
};
struct MissStats {
    std::size_t cpu_before = 0, dropped = 0;
    double dropped_mass = 0, max_dropped = 0;
};
inline bool fraction(double x) { return std::isfinite(x) && x >= 0 && x <= 1; }
inline bool valid_weights(std::span<const float> w) {
    return !w.empty() && std::all_of(w.begin(), w.end(), [](float x) { return std::isfinite(x) && x > 0; });
}
// Inputs must be original descending top-K (ties by expert ID). No mutation on
// disabled, malformed, or no-op input. Residency is a snapshot, >=0 means hit.
inline PriorStats gated_prior(std::span<const float> logits, std::span<const std::int32_t> res,
                              std::span<std::int32_t> ids, std::span<float> w, const PriorConfig& c) {
    PriorStats s;
    const auto k = ids.size(), e = logits.size();
    if (!c.enabled || c.protect_top < 2 || c.protect_top >= k || k >= e ||
        res.size() != e || w.size() != k || !valid_weights(w) || !c.candidate_window || !c.max_swaps ||
        !std::isfinite(c.margin_max) || c.margin_max < 0 || !fraction(c.removed_mass_max) ||
        !std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); })) return s;
    std::vector<std::size_t> order(e);
    std::iota(order.begin(), order.end(), 0);
    const auto better = [&](std::size_t a, std::size_t b) {
        return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
    };
    std::sort(order.begin(), order.end(), better);
    for (std::size_t i = 0; i < k; ++i)
        if (ids[i] < 0 || static_cast<std::size_t>(ids[i]) != order[i]) return s;
    const auto raw = [&](std::size_t i) { return std::exp(double(logits[i]) - logits[order[0]]); };
    double selected = 0;
    for (std::size_t i = 0; i < k; ++i) selected += raw(order[i]);
    std::vector<std::size_t> chosen(order.begin(), order.begin() + k);
    for (auto i : chosen) s.hits_before += res[i] >= 0;
    s.hits_after = s.hits_before;
    const auto window = std::min(c.candidate_window, e - k);
    for (std::size_t j = k; j < k + window && s.swaps < c.max_swaps; ++j) {
        const auto resident = order[j];
        if (res[resident] < 0) continue;
        // Weakest remaining original cold expert; replacements themselves are resident.
        std::size_t pos = k;
        while (pos > c.protect_top && res[chosen[pos - 1]] >= 0) --pos;
        if (pos == c.protect_top) {
            for (std::size_t a = 0; a < c.protect_top; ++a) s.anchor_blocked += res[chosen[a]] < 0;
            break;
        }
        --pos;
        const auto cold = chosen[pos];
        const double gap = double(logits[cold]) - logits[resident];
        if (gap > c.margin_max) { ++s.margin_blocked; continue; }
        const double removed = raw(cold) / selected;
        if (s.removed_mass + removed > c.removed_mass_max) { ++s.budget_blocked; continue; }
        const double incoming = raw(resident) / selected;
        if (!(incoming > 0)) continue;
        s.removed_mass += removed;
        s.mass_loss += removed - incoming;
        s.gap_sum += gap;
        ++s.swaps;
        ++s.hits_after;
        chosen[pos] = resident;
    }
    if (!s.swaps) return s;
    std::sort(chosen.begin(), chosen.end(), better);
    const double scale = std::accumulate(w.begin(), w.end(), 0.0);
    double sum = 0;
    for (auto i : chosen) sum += raw(i);
    for (std::size_t i = 0; i < k; ++i) {
        ids[i] = static_cast<std::int32_t>(chosen[i]);
        w[i] = static_cast<float>(scale * raw(chosen[i]) / sum);
    }
    return s;
}
// cpu[i] MUST represent the final CPU dispatch classification, not a local VRAM
// miss. The reference keeps fixed slots; dropped slots have zero weight.
// The caller must also suppress their tasks and publish the same weights to FFN.
inline MissStats miss_topk(std::span<float> w, std::span<const std::uint8_t> cpu,
                           const MissConfig& c, bool protected_layer = false) {
    MissStats s;
    const auto k = w.size();
    if (!c.enabled || protected_layer || cpu.size() != k || !valid_weights(w) ||
        c.min_keep == 0 || c.min_keep >= k || !c.max_drop || !fraction(c.mass) || c.mass == 0 ||
        !fraction(c.max_w) || !std::is_sorted(w.begin(), w.end(), std::greater<float>{})) return s;
    const double total = std::accumulate(w.begin(), w.end(), 0.0);
    for (auto is_cpu : cpu) s.cpu_before += is_cpu != 0;
    for (std::size_t j = k; j > c.min_keep && s.dropped < c.max_drop;) {
        --j;
        if (!cpu[j]) continue;
        const double p = w[j] / total;
        if (p > c.max_w || 1 - s.dropped_mass - p < c.mass) continue;
        s.dropped_mass += p;
        s.max_dropped = std::max(s.max_dropped, p);
        ++s.dropped;
        w[j] = 0;
    }
    if (s.dropped) {
        const double kept = std::accumulate(w.begin(), w.end(), 0.0);
        for (auto& x : w) x = static_cast<float>(double(x) * total / kept);
    }
    return s;
}
} // namespace strata::core::p2
