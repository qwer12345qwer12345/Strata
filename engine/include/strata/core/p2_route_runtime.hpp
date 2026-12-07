#pragma once
// P2 runtime control and allocation-free CPU row policy; CUDA ABI uses PODs below.
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace strata::core::p2 {
struct PriorParams {
    int protect = 2, window = 0, swaps = 0;
    double margin = 0, removed_max = 0;
};
struct PriorRow {
    int rows = 0, swaps = 0, margin_blocked = 0, anchor_blocked = 0, budget_blocked = 0;
    int hits_before = 0, hits_after = 0;
    double gap_sum = 0;
};
struct RuntimeMiss {
    int min_keep = 0, max_drop = 0;
    double mass = 1, max_w = 0;
};
struct RuntimeStats {
    uint64_t prior_rows = 0, swaps = 0, margin_blocked = 0, anchor_blocked = 0, budget_blocked = 0;
    uint64_t hits_before = 0, hits_after = 0, tokens = 0, cpu_rows = 0, dropped = 0;
    uint64_t cpu_jobs_before = 0, cpu_jobs_submitted = 0;
    double gap_sum = 0, dropped_mass = 0, max_dropped = 0;
    void add(const PriorRow& r) {
        prior_rows += r.rows; swaps += r.swaps; margin_blocked += r.margin_blocked;
        anchor_blocked += r.anchor_blocked; budget_blocked += r.budget_blocked;
        hits_before += r.hits_before; hits_after += r.hits_after; gap_sum += r.gap_sum;
    }
};
struct RuntimeConfig {
    bool prior_on = false, miss_on = false;
    PriorParams prior;
    RuntimeMiss miss;
    std::vector<int> protect_layers; // zero-based physical layer IDs; -1 means last
    std::string error;
    bool on() const { return prior_on || miss_on; }
    bool protected_layer(int64_t layer, int64_t layers) const {
        for (int i : protect_layers) if (layer == (i == -1 ? layers - 1 : i)) return true;
        return false;
    }
    bool geometry(int64_t e, int64_t k, int64_t layers) const {
        if (!on()) return true;
        if (e <= 0 || k <= 0 || k > 64 || k > e || layers <= 0 || e > std::numeric_limits<int>::max()) return false;
        if (prior_on && (prior.protect >= k || prior.window > e-k || prior.swaps > k-prior.protect)) return false;
        if (miss_on && (miss.min_keep >= k || miss.max_drop > k-miss.min_keep)) return false;
        for (int i : protect_layers) if (i >= layers) return false;
        return true;
    }
};
using Env = const char* (*)(const char*);
inline bool int_value(const char* s, int& v) {
    if (!s || !*s) return false;
    for (const char* p = s; *p; ++p) if (*p < '0' || *p > '9') return false;
    char* end = nullptr; errno = 0; const long n = std::strtol(s, &end, 10);
    if (errno || *end || n > std::numeric_limits<int>::max()) return false;
    v = static_cast<int>(n); return true;
}
inline bool real_value(const char* s, double& v) {
    if (!s || !*s) return false;
    for (const char* p = s; *p; ++p)
        if (!((*p >= '0' && *p <= '9') || *p == '.' || *p == 'e' || *p == 'E' || *p == '+' || *p == '-')) return false;
    char* end = nullptr; errno = 0; const double n = std::strtod(s, &end);
    if (errno || end == s || *end || !std::isfinite(n) || n < 0) return false;
    v = n; return true;
}
inline RuntimeConfig parse_runtime(Env env) {
    RuntimeConfig c;
    auto bad = [&](const char* key) { if (c.error.empty()) c.error = std::string("invalid ") + key; };
    auto flag = [&](const char* key, bool& v) {
        if (const char* s = env(key)) { int n = 0; if (!int_value(s, n) || n > 1) bad(key); else v = n != 0; }
    };
    auto integer = [&](const char* key, int& v, int lo) {
        if (const char* s = env(key)) { if (!int_value(s, v) || v < lo) bad(key); }
    };
    auto real = [&](const char* key, double& v, double hi) {
        if (const char* s = env(key)) { if (!real_value(s, v) || v > hi) bad(key); }
    };
    flag("STRATA_PRIOR_GATED", c.prior_on); flag("STRATA_MISS_TOPK", c.miss_on);
    integer("STRATA_PRIOR_PROTECT_TOP", c.prior.protect, 2);
    integer("STRATA_PRIOR_CAND_WINDOW", c.prior.window, 0);
    integer("STRATA_PRIOR_MAX_SWAPS", c.prior.swaps, 0);
    real("STRATA_PRIOR_MARGIN_MAX", c.prior.margin, std::numeric_limits<double>::max());
    real("STRATA_PRIOR_REMOVED_MASS_MAX", c.prior.removed_max, 1);
    integer("STRATA_MISS_TOPK_MIN_KEEP", c.miss.min_keep, 0);
    integer("STRATA_MISS_TOPK_MAX_DROP", c.miss.max_drop, 0);
    real("STRATA_MISS_TOPK_MASS", c.miss.mass, 1);
    real("STRATA_MISS_TOPK_MAX_W", c.miss.max_w, 1);
    if (const char* s = env("STRATA_MISS_TOPK_PROTECT_LAYERS"); s && *s) {
        std::string list(s); size_t start = 0;
        for (;;) {
            const auto end = list.find(',', start); const auto item = list.substr(start, end-start);
            int layer = 0;
            if (item == "last") layer = -1;
            else if (item != "first" && !int_value(item.c_str(), layer)) { bad("STRATA_MISS_TOPK_PROTECT_LAYERS"); break; }
            c.protect_layers.push_back(layer);
            if (end == std::string::npos) break;
            start = end + 1;
        }
    }
    if (c.prior_on && (!c.prior.window || !c.prior.swaps || c.prior.removed_max <= 0)) bad("STRATA_PRIOR_GATED budgets");
    if (c.miss_on && (!c.miss.min_keep || !c.miss.max_drop || c.miss.mass <= 0 || c.miss.max_w <= 0)) bad("STRATA_MISS_TOPK budgets");
    if (c.on()) for (const char* key : {"STRATA_ROUTE_PRIOR", "STRATA_ROUTE_RESIDENT", "STRATA_ROUTE_TAIL_SKIP", "STRATA_ROUTE_TAIL_RENORM"}) {
        if (const char* s = env(key); s && *s) { double v = 0; if (!real_value(s, v) || v != 0) bad(key); }
    }
    return c;
}
inline const RuntimeConfig& runtime_config() {
    static const RuntimeConfig c = parse_runtime([](const char* key) -> const char* { return std::getenv(key); });
    return c;
}
// Count jobs before pruning using the same expert grouping/MAXT rule as dispatch.
inline uint64_t cpu_job_count(const int32_t* ids, const int32_t* kind, int64_t n, int max_t) {
    uint64_t jobs = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (kind[i] != -1) continue;
        int rows = 0;
        for (int64_t j = 0; j < i; ++j) rows += kind[j] == -1 && ids[j] == ids[i];
        if (rows % max_t == 0) ++jobs;
    }
    return jobs;
}
// kind=-1 is final CPU, -3 is P2 dropped (distinct from legacy -2).
// w is the mapped row returned to the GPU; no allocation or mutation on no-op.
inline void prune_cpu_row(float* w, int32_t* kind, int k, const RuntimeMiss& c,
                          bool protect, RuntimeStats& s) {
    if (k <= 0) return;
    double total = 0;
    for (int j = 0; j < k; ++j) {
        if (!std::isfinite(w[j]) || w[j] <= 0 || (j && w[j] > w[j-1])) return;
        total += w[j];
    }
    ++s.tokens;
    for (int j = 0; j < k; ++j) s.cpu_rows += kind[j] == -1;
    if (protect || c.min_keep < 1 || c.min_keep >= k || c.max_drop <= 0) return;
    double d = 0; int n = 0;
    for (int j = k-1; j >= c.min_keep && n < c.max_drop; --j) {
        if (kind[j] != -1) continue;
        const double p = w[j] / total;
        if (p > c.max_w || 1-d-p < c.mass) continue;
        d += p; ++n; kind[j] = -3;
        s.max_dropped = std::max(s.max_dropped, p);
    }
    if (!n) return;
    for (int j = 0; j < k; ++j) w[j] = kind[j] == -3 ? 0.0f : static_cast<float>(w[j] / (1-d));
    s.dropped += n; s.dropped_mass += d;
}
} // namespace strata::core::p2
