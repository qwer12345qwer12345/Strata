#pragma once
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>
#include "strata/core/p2_cache_policy.hpp"

namespace strata::core {
struct FetchDampenerConfig {
    bool on = false;
    std::uint64_t hits = 2, history = 8, protection = 16, cooldown = 8;
    std::uint64_t swaps = 4, bytes = 8388608, syncs = 2;
    float anchor = 2.0f;
    std::uint64_t warmup_windows = 0;
    static bool enabled() {
        const char* v = std::getenv("STRATA_ADAPT_DAMPENER");
        return v && std::strcmp(v, "1") == 0;
    }
    static std::uint64_t number(const char* name, std::uint64_t def) {
        const char* v = std::getenv(name);
        if (!v || *v < '0' || *v > '9') return def;
        char* end = nullptr;
        errno = 0;
        const auto n = std::strtoull(v, &end, 10);
        return errno || *end ? def : n;
    }
    static FetchDampenerConfig from_env() {
        FetchDampenerConfig c;
        c.on = enabled();
        c.warmup_windows = number("STRATA_ADAPT_DAMP_WARMUP_WINDOWS", 0);
        c.hits = std::max<std::uint64_t>(2, number("STRATA_ADAPT_DAMPENER_HITS", c.hits));
        c.history = std::max<std::uint64_t>(1, number("STRATA_ADAPT_DAMPENER_HISTORY", c.history));
        c.protection = number("STRATA_ADAPT_DAMPENER_PROTECTION", c.protection);
        c.cooldown = number("STRATA_ADAPT_DAMPENER_COOLDOWN", c.cooldown);
        c.swaps = number("STRATA_ADAPT_DAMPENER_MAX_SWAPS", c.swaps);
        c.bytes = number("STRATA_ADAPT_DAMPENER_MAX_BYTES", c.bytes);
        c.syncs = number("STRATA_ADAPT_DAMPENER_MAX_SYNCS", c.syncs);
        if (const char* v = std::getenv("STRATA_ADAPT_DAMPENER_ANCHOR")) {
            char* end = nullptr;
            const float x = std::strtof(v, &end);
            if (end != v && !*end && std::isfinite(x) && x >= 1.0f && x <= 100.0f) c.anchor = x;
        }
        return c;
    }
};
class FetchDampener {
    struct Evidence { std::uint64_t seen = 0, hits = 0, promoted = 0, evicted = 0; };
    FetchDampenerConfig cfg_;
    std::vector<Evidence> entries_;
    std::uint64_t epoch_ = 0, swaps_ = 0, bytes_ = 0, syncs_ = 0;
    P2Warmup warmup_;
public:
    bool enabled() const { return cfg_.on; }
    bool warmup_enabled() const { return warmup_.enabled(); }
    bool relaxed() const { return warmup_.relaxed(); }
    void observe_residency(bool hit) { warmup_.observe(hit); }
    void configure(std::size_t count, FetchDampenerConfig cfg = FetchDampenerConfig::from_env()) {
        cfg_ = cfg;
        entries_.assign(cfg.on ? count : 0, {});
        epoch_ = swaps_ = bytes_ = syncs_ = 0;
        warmup_.reset(cfg.on ? cfg.warmup_windows : 0);
    }
    void begin(std::uint64_t epoch) {
        if (!enabled() || epoch <= epoch_) return;
        warmup_.next();
        epoch_ = epoch;
        swaps_ = bytes_ = syncs_ = 0;
    }
    void observe(std::size_t i) {
        if (!enabled() || !epoch_ || i >= entries_.size()) return;
        auto& e = entries_[i];
        if (e.seen == epoch_) return; // repeated routes and loop passes count only once
        if (!e.seen || epoch_ - e.seen > cfg_.history) e.hits = 0;
        e.seen = epoch_;
        if (e.hits < cfg_.hits) ++e.hits;
    }
    bool candidate(std::size_t i) const {
        if (!enabled()) return true;
        if (!epoch_ || i >= entries_.size()) return false;
        const auto& e = entries_[i];
        return (relaxed() ? e.seen == epoch_ : e.hits >= cfg_.hits && epoch_ - e.seen <= cfg_.history)
            && (!e.evicted || epoch_ - e.evicted > cfg_.cooldown);
    }
    bool evictable(std::size_t i) const {
        if (!enabled()) return true;
        if (!epoch_ || i >= entries_.size()) return false;
        const auto& e = entries_[i];
        return !e.promoted || epoch_ - e.promoted > cfg_.protection;
    }
    float victim(std::size_t i, float usage, bool profile_anchor) const {
        if (!enabled() || i >= entries_.size()) return usage;
        const auto& e = entries_[i];
        const float heat = e.seen && epoch_ - e.seen <= cfg_.history
            ? std::min(1.0f, static_cast<float>(e.hits) / static_cast<float>(cfg_.hits)) : 0.0f;
        const float profile = profile_anchor ? 1.0f / (1.0f + static_cast<float>(epoch_) / 32.0f) : 0.0f;
        return usage + (usage + 1.0f) * (cfg_.anchor - 1.0f) * std::max(heat, profile);
    }
    bool reserve(std::uint64_t blob, bool copyback, bool new_sync) {
        if (!enabled()) return true;
        if (!epoch_ || (copyback && blob > std::numeric_limits<std::uint64_t>::max() / 2)) return false;
        const auto cost = copyback ? blob * 2 : blob;
        const auto swap_limit = relaxed() ? p2_relaxed_limit(cfg_.swaps) : cfg_.swaps;
        const auto byte_limit = relaxed() ? p2_relaxed_limit(cfg_.bytes) : cfg_.bytes;
        if (swaps_ >= swap_limit || bytes_ > byte_limit || cost > byte_limit - bytes_ || (new_sync && syncs_ >= cfg_.syncs)) return false;
        ++swaps_;
        bytes_ += cost;
        if (new_sync) ++syncs_;
        return true;
    }
    void admitted(std::size_t in, std::size_t out) {
        if (!enabled() || !epoch_ || in >= entries_.size() || out >= entries_.size()) return;
        entries_[in].promoted = epoch_;
        entries_[out].evicted = epoch_;
        entries_[out].hits = 0;
    }
};
} // namespace strata::core
