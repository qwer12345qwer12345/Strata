#include "strata/kernels/loop_adapter.hpp"

namespace strata::kernels {

const LoopAdapter& loop_adapter() {
    static const LoopAdapter unloaded;
    return unloaded;
}

const LoopLoraPair* LoopAdapter::lora(int, int64_t, LoopTarget) const { return nullptr; }

bool loop_adapter_load(const std::string&, int, float, int64_t, int64_t, int64_t,
                       std::string&, std::string& error) {
    error = "loop_adapter: --loop-adapter requires a CUDA engine";
    return false;
}

bool loop_adapter_replicate(std::string&) { return true; }
void loop_adapter_free() {}

void loop_workspace_entry(const float*, const float*, float*, int, int, void*) {}
void loop_cross_pass_mixer(const float*, const float*, float*, int, int, int, void*) {}
void loop_lora_add(const float*, int, float*, int, int, int64_t, LoopTarget, int, void*) {}
void loop_lora_add_f16(const uint16_t*, int, float*, int, int, int64_t, LoopTarget, int, void*) {}
void loop_gdn_ab_epilogue(const float*, const float*, const float*, const float*,
                          float*, float*, int, int, void*) {}
void loop_cd_hidden(const float*, const float*, float*, float, int, void*) {}

}  // namespace strata::kernels
