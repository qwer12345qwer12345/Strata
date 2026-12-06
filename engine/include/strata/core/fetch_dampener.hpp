#pragma once

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::core {

struct FetchDampener {
    struct Config {
        bool enabled = false;
        uint64_t hits = 2, history = 8, protection = 3, cooldown = 2;
        uint64_t swaps = 16, bytes = 64ull << 20, syncs = 2;
        float anchor = 2.0f;
    } cfg;
    struct Evidence {
        uint64_t last_seen_epoch = 0, distinct_window_hits = 0;
        uint64_t last_promoted_epoch = 0, last_evicted_epoch = 0;
    };
    std::vector<Evidence> evidence;
    uint64_t epoch = 0, used_swaps = 0, used_bytes = 0, used_syncs = 0;
    bool open = false;

    static bool requested() {
        const char* v = std::getenv("STRATA_ADAPT_DAMPENER");
        return v && std::strcmp(v, "1") == 0;
    }
    static uint64_t number(const char* name, uint64_t fallback) {
        const char* v = std::getenv(name);
        if (!v || *v < '0' || *v > '9') return fallback;
        char* end = nullptr;
        errno = 0;
        const auto n = std::strtoull(v, &end, 10);
        return errno || *end ? fallback : (uint64_t) n;
    }
    static Config from_env() {
        Config c;
        c.enabled = requested();
        if (!c.enabled) return c;
        c.hits = std::max<uint64_t>(1, number("STRATA_ADAPT_DAMPENER_HITS", c.hits));
        c.history = number("STRATA_ADAPT_DAMPENER_HISTORY", c.history);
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
    void init(Config c, size_t n) {
        *this = FetchDampener{};
        cfg = c;
        if (cfg.enabled) evidence.resize(n);
    }
    bool enabled() const { return cfg.enabled; }
    void begin() {
        if (!enabled() || open) return;
        ++epoch;
        used_swaps = used_bytes = used_syncs = 0;
        open = true;
    }
    // Keep the just-finished window's budget for the ordinary adaptive refill.
    void finish() { if (enabled()) { begin(); open = false; } }
    void observe(size_t i) {
        if (!enabled() || !open || i >= evidence.size()) return;
        auto& e = evidence[i];
        if (e.last_seen_epoch == epoch) return;
        if (!e.last_seen_epoch || epoch - e.last_seen_epoch > cfg.history) e.distinct_window_hits = 0;
        e.last_seen_epoch = epoch;
        if (e.distinct_window_hits != std::numeric_limits<uint64_t>::max()) ++e.distinct_window_hits;
    }
    bool promote(size_t i) const {
        if (!enabled()) return true;
        if (!epoch || i >= evidence.size()) return false;
        const auto& e = evidence[i];
        return e.distinct_window_hits >= cfg.hits && e.last_seen_epoch &&
               epoch - e.last_seen_epoch <= cfg.history &&
               (!e.last_evicted_epoch || epoch - e.last_evicted_epoch > cfg.cooldown);
    }
    bool evict(size_t i) const {
        if (!enabled()) return true;
        if (!epoch || i >= evidence.size()) return false;
        const auto& e = evidence[i];
        return !e.last_promoted_epoch || epoch - e.last_promoted_epoch > cfg.protection;
    }
    float victim(size_t i, float usage, bool profile_anchor = false) const {
        if (!enabled() || i >= evidence.size() || cfg.anchor == 1.0f) return usage;
        const auto& e = evidence[i];
        const float heat = e.last_seen_epoch && epoch - e.last_seen_epoch <= cfg.history
            ? std::min(1.0f, (float)e.distinct_window_hits / 4.0f) / (1.0f + (float)(epoch - e.last_seen_epoch)) : 0.0f;
        const float strength = std::max(heat, profile_anchor ? 1.0f / (1.0f + (float)epoch / 32.0f) : 0.0f);
        return usage + (usage + 1.0f) * (cfg.anchor - 1.0f) * strength;
    }
    bool reserve(uint64_t blob, bool copyback, bool new_sync) {
        if (!enabled()) return true;
        const uint64_t count = copyback ? 2 : 1;
        if (!epoch || used_swaps >= cfg.swaps || blob > (cfg.bytes - used_bytes) / count ||
            (new_sync && used_syncs >= cfg.syncs)) return false;
        ++used_swaps;
        used_bytes += blob * count;
        used_syncs += new_sync ? 1 : 0;
        return true;
    }
    void promoted(size_t in) {
        if (enabled() && in < evidence.size()) evidence[in].last_promoted_epoch = epoch;
    }
    void evicted(size_t out) {
        if (!enabled() || out >= evidence.size()) return;
        evidence[out].last_evicted_epoch = epoch;
        evidence[out].distinct_window_hits = 0;
        evidence[out].last_seen_epoch = 0;
    }
    void swapped(size_t in, size_t out) { promoted(in); evicted(out); }
};

}  // namespace strata::core
