#pragma once
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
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
    P2RecoveryConfig recovery;
    std::uint64_t steady_slots = 0, background_bytes = 0;
    // Only the actual Inclusive path can redirect already scheduled H2D into a slot.
    bool configure_recovery(bool inclusive, std::uint64_t resident_slots) {
        if (!on || !warmup_windows) return true;
        const auto positive = [](const char* name) { return p2_fraction(std::getenv(name), 0, std::numeric_limits<double>::max()); };
        const auto fast = positive("STRATA_ADAPT_DAMP_FAST_WINDOWS");
        const auto slow = positive("STRATA_ADAPT_DAMP_SLOW_WINDOWS");
        const auto drop = p2_fraction(std::getenv("STRATA_ADAPT_DAMP_DROP"), 0, 1);
        const auto resume = p2_fraction(std::getenv("STRATA_ADAPT_DAMP_RESUME"), 0, 1);
        const auto turnover = p2_fraction(std::getenv("STRATA_ADAPT_DAMP_STEADY_TURNOVER"), 0, 1);
        const auto slack = positive("STRATA_ADAPT_DAMP_PCIE_SLACK_US");
        const auto measured = positive("STRATA_ADAPT_DAMP_H2D_GBPS");
        if (inclusive && resident_slots && fast && slow && drop && resume && turnover && *turnover > 0 && slack &&
            (*slack == 0 || (measured && *measured > 0))) {
            recovery = {warmup_windows, *fast, *slow, *drop, *resume};
            steady_slots = p2_floor_u64(static_cast<double>(resident_slots) * *turnover);
            background_bytes = p2_background_bytes(measured.value_or(0), *slack);
        }
        if (!recovery.valid() || !steady_slots) {
            recovery = {};
            std::fprintf(stderr, "strata: P2 recovery disabled: requires active Inclusive Host, valid fast/slow/drop/resume, steady turnover and PCIe slack (positive slack requires measured H2D rate); refusing requested recovery configuration\n");
            return false;
        }
        return true;
    }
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
    std::uint64_t background_used_ = 0, completed_epoch_ = 0;
public:
    bool enabled() const { return cfg_.on; }
    bool warmup_enabled() const { return warmup_.enabled(); }
    bool relaxed() const { return warmup_.relaxed(); }
    void observe_counts(std::uint64_t hits, std::uint64_t total) { warmup_.observe(hits, total); }
    void complete(std::uint64_t epoch) {
        if (warmup_enabled() && epoch == epoch_ && epoch > completed_epoch_) {
            warmup_.complete();
            completed_epoch_ = epoch;
        }
    }
    void configure(std::size_t count, FetchDampenerConfig cfg = FetchDampenerConfig::from_env()) {
        cfg_ = cfg;
        entries_.assign(cfg.on ? count : 0, {});
        epoch_ = swaps_ = bytes_ = syncs_ = 0;
        background_used_ = completed_epoch_ = 0;
        warmup_.reset(cfg.on ? cfg.recovery : P2RecoveryConfig{});
    }
    void begin(std::uint64_t epoch) {
        if (!enabled() || epoch <= epoch_) return;
        warmup_.begin();
        background_used_ = 0;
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
        if (relaxed()) return e.seen == epoch_; // recovery releases policy cooldown, not slot safety
        return e.hits >= cfg_.hits && epoch_ - e.seen <= cfg_.history
            && (!e.evicted || epoch_ - e.evicted > cfg_.cooldown);
    }
    bool evictable(std::size_t i) const {
        if (!enabled()) return true;
        if (!epoch_ || i >= entries_.size()) return false;
        const auto& e = entries_[i];
        return relaxed() || !e.promoted || epoch_ - e.promoted > cfg_.protection;
    }
    float victim(std::size_t i, float usage, bool profile_anchor) const {
        if (!enabled() || relaxed() || i >= entries_.size()) return usage;
        const auto& e = entries_[i];
        const float heat = e.seen && epoch_ - e.seen <= cfg_.history
            ? std::min(1.0f, static_cast<float>(e.hits) / static_cast<float>(cfg_.hits)) : 0.0f;
        const float profile = profile_anchor ? 1.0f / (1.0f + static_cast<float>(epoch_) / 32.0f) : 0.0f;
        return usage + (usage + 1.0f) * (cfg_.anchor - 1.0f) * std::max(heat, profile);
    }
    bool reserve(std::uint64_t blob, bool copyback, bool new_sync, bool already_streaming = false) {
        if (!enabled()) return true;
        if (!epoch_ || (copyback && blob > std::numeric_limits<std::uint64_t>::max() / 2)) return false;
        const auto cost = copyback ? blob * 2 : blob;
        if (warmup_enabled()) {
            if (copyback || new_sync) return false; // Inclusive recovery is H2D-only.
            // Redirecting an already scheduled H2D has zero incremental link bytes.
            // Separate adaptive transfers consume only the explicitly supplied H2D slack.
            if (!relaxed() && swaps_ >= cfg_.steady_slots) return false;
            if (!already_streaming) {
                if (blob > cfg_.background_bytes - background_used_) return false;
                background_used_ += blob;
            }
            ++swaps_;
            return true;
        }
        if (swaps_ >= cfg_.swaps || bytes_ > cfg_.bytes || cost > cfg_.bytes - bytes_ || (new_sync && syncs_ >= cfg_.syncs)) return false;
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
