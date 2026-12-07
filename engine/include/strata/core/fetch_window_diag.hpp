#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::core {
struct FetchWindowDiag {
    std::uint64_t epoch = 0, admitted = 0, fetch_skipped_unsafe_overwrite = 0;
    std::uint64_t copyback_bytes = 0, copyback_syncs = 0, dampened = 0;
    static bool enabled() {
        const char* v = std::getenv("STRATA_DIAG_FETCH");
        return v && std::strcmp(v, "1") == 0;
    }
    void begin(std::uint64_t id) { *this = {}; epoch = id; }
    void emit(std::FILE* f = stderr) const {
        if (enabled() && epoch)
            std::fprintf(f, "strata fetch_window epoch=%llu admitted=%llu fetch_skipped_unsafe_overwrite=%llu copyback_bytes=%llu copyback_syncs=%llu dampened=%llu\n",
                         static_cast<unsigned long long>(epoch), static_cast<unsigned long long>(admitted),
                         static_cast<unsigned long long>(fetch_skipped_unsafe_overwrite),
                         static_cast<unsigned long long>(copyback_bytes), static_cast<unsigned long long>(copyback_syncs),
                         static_cast<unsigned long long>(dampened));
    }
};
} // namespace strata::core
