// Counts which of a verified token's history cells were already selected by the previous window.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace strata::core {

struct QsaHistoryCounts {
    int64_t queries = 0;
    int64_t history = 0;
    int64_t reused = 0;
    int64_t older = 0;
    int64_t older_reused = 0;

    // QSA emits unique ascending logical positions. Only history already committed when drafting started
    // can be shared. The anchor and the speculative block's own cells are excluded from both denominators.
    void add(std::span<const int32_t> previous, std::span<const int32_t> selected, int64_t anchor, int window) {
        ++queries;
        std::size_t i = 0;
        for (const int32_t id : selected) {
            if (id >= anchor) break;
            while (i < previous.size() && previous[i] < id) ++i;
            const bool matched = i < previous.size() && previous[i] == id;
            const bool outside = id <= anchor - window;
            ++history;
            reused += matched;
            older += outside;
            older_reused += outside && matched;
        }
    }
};

}  // namespace strata::core
