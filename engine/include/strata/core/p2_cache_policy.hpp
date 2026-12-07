#pragma once
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>

namespace strata::core {
inline std::optional<double> p2_fraction(const char* v, double lo, double hi) {
    if (!v || !*v) return std::nullopt;
    char* end = nullptr;
    errno = 0;
    const double x = std::strtod(v, &end);
    if (errno || end == v || *end || !std::isfinite(x)) return std::nullopt;
    return std::clamp(x, lo, hi);
}
inline bool p2_inclusive_scale_requested() {
    const char* v = std::getenv("STRATA_PCIE_INCLUSIVE_SCALE");
    return v && std::strcmp(v, "1") == 0;
}
// Effective replacement weight, NOT measured link bandwidth. Traditional replacement
// pays H2D + D2H; an active immutable host mirror pays H2D alone.
inline double p2_pcie_share(double link, double pool_cost, double ceiling, bool scale, bool inclusive) {
    const double effective = scale && inclusive ? 2.0 * link : link;
    return std::min(ceiling, std::max(0.10, std::round(effective / (effective + pool_cost) * 20.0) / 20.0));
}
inline std::uint64_t p2_relaxed_limit(std::uint64_t n) {
    constexpr auto max = std::numeric_limits<std::uint64_t>::max();
    return n > max / 8 ? max : n * 8;
}
// Count only completed, nonempty windows. Hysteresis avoids alternating budgets
// around a single threshold; no current-window partial hit rate enters decisions.
class P2Warmup {
    std::uint64_t minimum_ = 0, completed_ = 0, hits_ = 0, total_ = 0;
    bool relaxed_ = false;
public:
    void reset(std::uint64_t minimum) { minimum_ = minimum; completed_ = hits_ = total_ = 0; relaxed_ = minimum != 0; }
    bool enabled() const { return minimum_ != 0; }
    bool relaxed() const { return relaxed_; }
    void observe(bool hit) { if (enabled()) { ++total_; if (hit) ++hits_; } }
    void next() {
        if (!enabled() || !total_) return;
        if (completed_ != std::numeric_limits<std::uint64_t>::max()) ++completed_;
        const double rate = static_cast<double>(hits_) / static_cast<double>(total_);
        if (completed_ < minimum_ || rate < 0.60) relaxed_ = true;
        else if (rate >= 0.68) relaxed_ = false;
        hits_ = total_ = 0;
    }
};
} // namespace strata::core
