#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::core {

// Host-thread counters for serial ADAPT_FETCH windows. No clock reads or I/O when disabled.
struct FetchWindowDiag {
    using Clock = std::chrono::steady_clock;
    using Stamp = Clock::time_point;
    static bool from_env() {
        const char* value = std::getenv("STRATA_DIAG_FETCH");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }
    bool enabled = from_env();
    uint64_t epoch = 0;
    uint64_t admitted = 0, skipped_unsafe_overwrite = 0, copyback_bytes = 0, copyback_sync_ns = 0;
    uint64_t admission_scan_ns = 0, commit_ns = 0;

    Stamp start() const { return enabled ? Clock::now() : Stamp{}; }
    void elapsed(uint64_t& counter, Stamp since) const {
        if (enabled)
            counter += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - since).count();
    }
    void finish(std::FILE* output = stderr) {
        if (!enabled) return;
        std::fprintf(output, "strata fetch: window=%llu fetch_admitted_window=%llu fetch_skipped_unsafe_overwrite=%llu fetch_copyback_bytes=%llu "
                             "fetch_copyback_sync_us=%.3f fetch_admission_scan_us=%.3f fetch_commit_us=%.3f\n",
                     (unsigned long long) ++epoch, (unsigned long long) admitted,
                     (unsigned long long) skipped_unsafe_overwrite, (unsigned long long) copyback_bytes, copyback_sync_ns / 1000.0,
                     admission_scan_ns / 1000.0, commit_ns / 1000.0);
        admitted = skipped_unsafe_overwrite = copyback_bytes = copyback_sync_ns = admission_scan_ns = commit_ns = 0;
    }
};

}  // namespace strata::core
