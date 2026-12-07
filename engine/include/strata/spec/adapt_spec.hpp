#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <cstdlib>
#include <span>
#include <vector>

namespace strata::spec {
// Strict opt-in switches. No synchronization is added unless explicitly requested.
inline bool spec_env_flag(const char* name, bool fallback = false) {
    const char* value = std::getenv(name);
    return value == nullptr ? fallback : value[0] == '1' && value[1] == '\0';
}

// One physical expert dispatch (layer / loop visit / token group) reads a union of
// weights. Count actual classified entries, not estimates based on model averages.
// kind -1 = CPU, 0 = local VRAM, 1 = PCIe, 2 = peer/remote, -2 = skipped.
struct ColdExpertStats {
    std::uint64_t bytes = 0, entries = 0, unique = 0, pcie_bytes = 0, dma_requested_bytes = 0;
    std::vector<std::uint8_t> seen;
    void reset() { bytes = entries = unique = pcie_bytes = dma_requested_bytes = 0; }
    void note_dma(std::uint64_t fetches, std::uint64_t blob_bytes) { dma_requested_bytes += fetches * blob_bytes; }
    void record(std::span<const std::int32_t> ids, std::span<const std::int32_t> kinds,
                std::size_t n_expert, std::uint64_t blob_bytes) {
        if (ids.size() != kinds.size()) return;
        seen.assign(n_expert, 0);
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const auto id = ids[i], kind = kinds[i];
            if (id < 0 || static_cast<std::size_t>(id) >= n_expert || (kind != -1 && kind != 1)) continue;
            ++entries;
            auto& mark = seen[static_cast<std::size_t>(id)];
            if ((mark & 1u) == 0) { ++unique; bytes += blob_bytes; mark |= 1u; }
            if (kind == 1 && (mark & 2u) == 0) { pcie_bytes += blob_bytes; mark |= 2u; }
        }
    }
};

// Window width includes the anchor, not just drafts.
struct AdaptSpecSample {
    int rows = 0;
    int accepted = 0; // accepted drafts, excluding anchor
    double round_ms = 0;
    std::uint64_t cold_bytes = 0; // non-VRAM weight footprint; not a hardware PCIe counter
    std::uint64_t cold_entries = 0;
    std::uint64_t cold_union = 0;
};
class AdaptSpec {
    struct Stat { unsigned count = 0; double score = 0; };
    static constexpr std::array<int,4> sizes{2,3,4,6};
    std::array<Stat,4> stats_{};
    int current_ = 0;
    unsigned rounds_ = 0;
    static int index(int rows) {
        for (int i=0;i<static_cast<int>(sizes.size());++i) if (sizes[static_cast<std::size_t>(i)] == rows) return i;
        return -1;
    }
public:
    // Confidence rules may shorten this further; do not round their result up.
    int choose(int cap) {
        if (cap < 2) return 1;
        int last = 0;
        while (last+1 < static_cast<int>(sizes.size()) && sizes[static_cast<std::size_t>(last+1)] <= cap) ++last;
        current_ = std::min(current_,last);
        if (rounds_ != 0 && rounds_%16 == 0) {
            // Sparse exploration, bounded to one neighbouring width.
            int other = (current_+1 <= last) ? current_+1 : std::max(0,current_-1);
            if (rounds_%32 == 0 && current_>0) other=current_-1;
            return sizes[static_cast<std::size_t>(other)];
        }
        return sizes[static_cast<std::size_t>(current_)];
    }
    static double reuse(const AdaptSpecSample& s) {
        if (s.cold_entries == 0 || s.cold_union > s.cold_entries) return 0;
        return 1.0 - static_cast<double>(s.cold_union)/static_cast<double>(s.cold_entries);
    }
    bool observe(const AdaptSpecSample& s, int cap) {
        if (s.rows < 1 || s.rows > cap || s.accepted < 0 || s.accepted >= s.rows ||
            !std::isfinite(s.round_ms) || s.round_ms <= 0 || s.cold_union > s.cold_entries ||
            (s.cold_bytes != 0 && s.cold_union == 0)) return false;
        // Confidence may clip a trial to a non-candidate width. Advance the
        // exploration cadence anyway, without training a nonexistent arm.
        ++rounds_;
        const int i=index(s.rows);
        if (i < 0) return false;
        // Estimated bandwidth cost is a regularizer, not measured transfer time.
        // 16 GiB/s is an experimental tuning constant; natural round_ms is the primary metric.
        const double tokens=static_cast<double>(s.accepted+1);
        const double ms_per_token=s.round_ms/tokens;
        const double cold_ms=static_cast<double>(s.cold_bytes)/(16.0*1024.0*1024.0*1024.0)*1000.0/tokens;
        const double value=ms_per_token + 0.10*cold_ms*(1.0-reuse(s));
        auto& st=stats_[static_cast<std::size_t>(i)];
        st.score=st.count == 0 ? value : 0.8*st.score+0.2*value;
        if (st.count < std::numeric_limits<unsigned>::max()) ++st.count;
        // Don't switch on a single outlier; require repeated evidence and 5% improvement.
        if (sizes[static_cast<std::size_t>(current_)] > cap) (void)choose(cap);
        const auto& old=stats_[static_cast<std::size_t>(current_)];
        if (i!=current_ && st.count>=3 && old.count>=3 && st.score<0.95*old.score) current_=i;
        return true;
    }
};
} // namespace strata::spec
