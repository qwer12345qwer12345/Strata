#include "strata/core/fetch_window_diag.hpp"
#include <cstdio>
#include <cstring>

int main() {
    using strata::core::FetchWindowDiag;
    FetchWindowDiag d;
    std::FILE* f = std::tmpfile();
    if (!f) return 1;
    d.enabled = false;
    uint64_t counter = 0;
    d.elapsed(counter, d.start());
    d.finish(f);
    if (counter != 0 || d.epoch != 0 || std::ftell(f) != 0) return 2;
    d.enabled = true;
    d.admitted = 3;
    d.skipped_unsafe_overwrite = 2;
    d.copyback_bytes = 123456;
    d.copyback_sync_ns = 1250;
    d.admission_scan_ns = 2500;
    d.commit_ns = 8750;
    d.finish(f);
    if (d.epoch != 1 || d.admitted || d.skipped_unsafe_overwrite || d.copyback_bytes || d.copyback_sync_ns || d.admission_scan_ns || d.commit_ns)
        return 3;
    d.finish(f);  // an empty window must also be reported, without stale values
    std::rewind(f);
    char line[512];
    if (!std::fgets(line, sizeof line, f) ||
        !std::strstr(line, "window=1 fetch_admitted_window=3 fetch_skipped_unsafe_overwrite=2 fetch_copyback_bytes=123456") ||
        !std::strstr(line, "fetch_copyback_sync_us=1.250 fetch_admission_scan_us=2.500 fetch_commit_us=8.750"))
        return 4;
    if (!std::fgets(line, sizeof line, f) ||
        !std::strstr(line, "window=2 fetch_admitted_window=0 fetch_skipped_unsafe_overwrite=0 fetch_copyback_bytes=0") ||
        !std::strstr(line, "fetch_copyback_sync_us=0.000 fetch_admission_scan_us=0.000 fetch_commit_us=0.000"))
        return 5;
    if (std::fgets(line, sizeof line, f)) return 6;
    std::fclose(f);
    std::puts("fetch_window_diag_test: PASS");
    return 0;
}
