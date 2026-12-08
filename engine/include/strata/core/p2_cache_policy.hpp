#pragma once
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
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
// A calibration of H2D service rate, not an inferred benefit from D2H elimination.
// A separately supplied link capacity is mandatory to allow any increase.
inline double p2_link_scale(double link, double requested, double capacity, bool inclusive) {
    if (!inclusive || !(link > 0) || !(capacity > link)) return 1.0;
    return std::clamp(requested, 1.0, capacity / link);
}
inline double p2_balance(double stream_ms, double cpu_ms, double extra_ms) {
    if (!(stream_ms > 0) || !(cpu_ms > 0)) return 0;
    return std::clamp((cpu_ms - extra_ms) / (stream_ms + cpu_ms), 0.0, 1.0);
}
inline double p2_pcie_share(double link, double pool_cost, double ceiling, double scale) {
    const double effective = link * scale;
    const double raw = effective / (effective + pool_cost);
    const double neutral = link / (link + pool_cost);
    // Anchor the continuous correction to the shipped 0.05-quantized neutral
    // share. Otherwise changing 1.0 to 1.000001 can itself jump by 0.025.
    const double anchored = std::round(neutral * 20.0) / 20.0 + (raw - neutral);
    return std::min(ceiling, std::max(0.10, anchored));
}
template<class Range>
inline void p2_decay_usage(Range& usage, float decay) {
    for (float& v : usage) v *= decay;
}
inline std::uint64_t p2_floor_u64(double v) {
    if (!(v > 0)) return 0;
    const auto max = std::numeric_limits<std::uint64_t>::max();
    return v >= static_cast<double>(max) ? max : static_cast<std::uint64_t>(v);
}
// GB/s * microseconds * 1000 = bytes. Zero allowance means no extra H2D.
inline std::uint64_t p2_background_bytes(double h2d_gbps, double slack_us) {
    return p2_floor_u64(h2d_gbps * slack_us * 1000.0);
}
struct P2RecoveryConfig {
    std::uint64_t minimum = 0;
    double fast = 0, slow = 0, drop = 0, resume = 0; // EMA half-lives in windows; relative fractions
    bool valid() const {
        return minimum && std::isfinite(fast) && std::isfinite(slow) && fast > 0 && slow > fast &&
               drop > 0 && drop <= 1 && resume > 0 && resume < drop;
    }
};
class P2Warmup {
    P2RecoveryConfig cfg_;
    std::uint64_t completed_ = 0, hits_ = 0, total_ = 0;
    double fast_ = 0, slow_ = 0, fast_gain_ = 0, slow_gain_ = 0;
    bool relaxed_ = false, next_relaxed_ = false;
public:
    void reset(P2RecoveryConfig cfg) {
        cfg_ = cfg; completed_ = hits_ = total_ = 0; fast_ = slow_ = 0;
        relaxed_ = next_relaxed_ = cfg_.valid();
        fast_gain_ = relaxed_ ? -std::expm1(-std::log(2.0) / cfg_.fast) : 0;
        slow_gain_ = relaxed_ ? -std::expm1(-std::log(2.0) / cfg_.slow) : 0;
    }
    bool enabled() const { return cfg_.valid(); }
    bool relaxed() const { return relaxed_; }
    double fast() const { return fast_; }
    double slow() const { return slow_; }
    void begin() { hits_ = total_ = 0; relaxed_ = next_relaxed_; }
    void observe(std::uint64_t hits, std::uint64_t total) {
        if (enabled() && hits <= total) { hits_ += hits; total_ += total; }
    }
    void complete() {
        if (!enabled() || !total_) return;
        const double h = static_cast<double>(hits_) / static_cast<double>(total_);
        hits_ = total_ = 0;
        if (!completed_) fast_ = slow_ = h;
        else {
            fast_ += fast_gain_ * (h - fast_);
            slow_ += slow_gain_ * (h - slow_);
        }
        if (completed_ != std::numeric_limits<std::uint64_t>::max()) ++completed_;
        if (completed_ < cfg_.minimum || !(slow_ > 0)) { next_relaxed_ = true; return; }
        const double gap = (slow_ - fast_) / slow_;
        if (gap > cfg_.drop) next_relaxed_ = true;
        else if (next_relaxed_ && std::abs(gap) <= cfg_.resume) next_relaxed_ = false;
    }
};
} // namespace strata::core
