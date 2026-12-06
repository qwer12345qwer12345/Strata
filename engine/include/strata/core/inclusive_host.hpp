#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::core {

// The FileExpertSource arena owns the storage. This state only permits publishing a
// complete, immutable mapping; a failed attempt leaves the exclusive path untouched.
class InclusiveHostState {
    bool active_ = false;
public:
    static bool requested() {
        const char* v = std::getenv("STRATA_EXPERT_INCLUSIVE_HOST");
        return v && std::strcmp(v, "1") == 0;
    }
    static bool fits(uint64_t bytes, uint64_t available, uint64_t headroom, uint64_t cap) {
        return bytes != 0 && bytes <= cap && available >= headroom && bytes <= available - headroom;
    }
    static bool complete(const std::vector<uint64_t>& offsets, size_t experts,
                         const std::vector<uint64_t>& layer_bytes, uint64_t bytes) {
        if (!experts || layer_bytes.empty() || layer_bytes.size() > std::numeric_limits<size_t>::max() / experts ||
            offsets.size() != experts * layer_bytes.size()) return false;
        uint64_t at = 0;
        for (size_t l = 0; l < layer_bytes.size(); ++l) {
            const uint64_t n = layer_bytes[l];
            if (!n) return false;
            for (size_t e = 0; e < experts; ++e) {
                if (offsets[l * experts + e] != at || n > bytes - at) return false;
                at += n;
            }
        }
        return at == bytes;
    }
    bool activate(const std::vector<uint64_t>& offsets, size_t experts,
                  const std::vector<uint64_t>& layer_bytes, uint64_t bytes) {
        if (active_ || !complete(offsets, experts, layer_bytes, bytes)) return false;
        active_ = true;
        return true;
    }
    bool active() const { return active_; }
    bool needs_copyback() const { return !active_; }
    bool allows_host_mutation() const { return !active_; }
    void reset() { active_ = false; }
};

// Serial, single-group verifier only. The plan may overwrite a slot whose old
// expert is not routed anywhere in that layer's window. No residency publication
// until the caller has observed successful completion of the existing graph.
class InclusiveSlotUpdates {
public:
    struct Update { size_t in, out; int32_t slot; };
private:
    std::vector<Update> pending_;
    static bool matches(const Update& x, const int32_t* res, size_t count) {
        return res && x.in < count && x.out < count && x.in != x.out && x.slot >= 0 &&
               res[x.in] < 0 && res[x.out] == x.slot;
    }
public:
    bool empty() const { return pending_.empty(); }
    void prepare(size_t count) { pending_.reserve(count); }
    bool stage(const int32_t* res, size_t count, size_t in, size_t out, int32_t slot, bool safe) {
        const Update x{in, out, slot};
        if (!safe || pending_.size() == pending_.capacity() || !matches(x, res, count)) return false;
        for (const auto& p : pending_)
            if (p.slot == slot || p.in == in || p.out == out || p.in == out || p.out == in) return false;
        pending_.push_back(x);
        return true;
    }
    template<class Published>
    bool commit(int32_t* res, size_t count, bool graph_completed, Published publish) {
        if (!graph_completed) return false;
        for (const auto& x : pending_) if (!matches(x, res, count)) return false;
        for (const auto& x : pending_) {
            res[x.out] = -1;
            res[x.in] = x.slot;
            publish(x);
        }
        pending_.clear();
        return true;
    }
};

}  // namespace strata::core
