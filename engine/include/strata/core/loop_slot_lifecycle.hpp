#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::core {
// The schedule contains physical layer indices, not GDN/QSA state slots.
// Only the final visit of a host-planned, single-group serial graph can admit.
class LoopSlotLifecycle {
    std::vector<std::size_t> last_;
    std::size_t steps_ = 0;
    bool armed_ = false;
public:
    template<class Steps>
    void begin(const Steps& steps, std::size_t layers, int groups, bool host_serial) {
        steps_ = steps.size();
        armed_ = host_serial && groups == 1 && steps_ != 0;
        last_.assign(layers, steps_);
        for (std::size_t i = 0; i < steps_; ++i) {
            const auto layer = steps[i].layer;
            if (layer < 0 || static_cast<std::size_t>(layer) >= layers) { armed_ = false; continue; }
            last_[static_cast<std::size_t>(layer)] = i;
        }
    }
    bool safe(std::size_t step, std::int64_t layer) const {
        return armed_ && step < steps_ && layer >= 0 && static_cast<std::size_t>(layer) < last_.size()
            && last_[static_cast<std::size_t>(layer)] == step;
    }
};
} // namespace strata::core
