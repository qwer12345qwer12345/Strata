#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::core {
inline bool inclusive_host_requested() {
    const char* v = std::getenv("STRATA_EXPERT_INCLUSIVE_HOST");
    return v && std::strcmp(v, "1") == 0;
}
// The loader's full plan is in physical-layer order with immutable, nonoverlapping offsets.
inline bool inclusive_host_complete(const std::vector<std::uint64_t>& offsets,
                                    const std::vector<std::uint64_t>& layer_bytes,
                                    std::size_t experts, std::uint64_t bytes) {
    if (!experts || layer_bytes.empty() || offsets.size() / experts != layer_bytes.size()
        || offsets.size() % experts != 0 || !bytes) return false;
    std::uint64_t at = 0;
    for (std::size_t i = 0; i < offsets.size(); ++i) {
        const auto n = layer_bytes[i / experts];
        if (offsets[i] != at || !n || n > bytes - at) return false;
        at += n;
    }
    return at == bytes;
}
struct InclusiveSlotUpdate { std::int32_t in, out, slot; };
// A reservation is made before a graph publishes dst2. Do not mutate either map entry
// until the existing graph completion fence. Failure after publication is fatal.
class InclusiveSlotUpdates {
    std::vector<InclusiveSlotUpdate> updates_;
public:
    bool empty() const { return updates_.empty(); }
    bool reserve(const std::int32_t* map, std::size_t count, InclusiveSlotUpdate u) {
        if (!map || u.in < 0 || u.out < 0 || u.in == u.out || u.slot < 0
            || static_cast<std::size_t>(u.in) >= count || static_cast<std::size_t>(u.out) >= count
            || map[u.in] >= 0 || map[u.out] != u.slot) return false;
        for (const auto& p : updates_)
            if (p.slot == u.slot || p.in == u.in || p.in == u.out || p.out == u.in || p.out == u.out) return false;
        updates_.push_back(u);
        return true;
    }
    bool commit(std::int32_t* map, std::size_t count, std::vector<std::int32_t>& dirty) {
        for (const auto& u : updates_)
            if (!map || static_cast<std::size_t>(u.in) >= count || static_cast<std::size_t>(u.out) >= count
                || map[u.in] >= 0 || map[u.out] != u.slot) return false;
        for (const auto& u : updates_) {
            map[u.out] = -1;
            map[u.in] = u.slot;
            dirty.push_back(u.out);
            dirty.push_back(u.in);
        }
        updates_.clear();
        return true;
    }
};
} // namespace strata::core
