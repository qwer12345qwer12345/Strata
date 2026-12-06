#pragma once
#include "iq4_cache.hpp"
#include <vector>
namespace strata::kernels::cpu::iq4 {
// One prepared Q8_0 activation. Each 128-weight block has FOUR independently
// scaled 32-value groups; correction[k] = 128 * sum(q[32*k..32*k+31]).
// Allocate before publishing worker tasks; load exactly once after quantizing.
class Activation {
public:
    bool allocate(int n) noexcept {
        if(n<=0||n%128)return false;
        try { q_.resize(size_t(n)); d_.resize(size_t(n)/32); correction_.resize(size_t(n)/32); }
        catch(...){q_.clear();d_.clear();correction_.clear();return false;}
        return true;
    }
    void load(const void* raw) noexcept {prepare_act(raw,int(q_.size()),q_.data(),d_.data(),correction_.data());}
    ActView view() const noexcept {return {q_.data(),d_.data(),correction_.data()};}
private:
    std::vector<int8_t> q_;
    std::vector<float> d_;
    std::vector<int32_t> correction_;
};
// Optional sidecar array parallel to ExpertJobMulti. No per-job allocation
// when disabled. Gate views alias the layer's token activations; each Down
// pointer owns a DIFFERENT expert/token intermediate. Lease stays immutable
// through both phases; disjoint row tasks only write their output range.
inline constexpr int kTokens=8;
struct Job {
    Cache::Lease lease;
    Isa isa=Isa::unavailable;
    ActView gu[kTokens]{};
    Activation* down[kTokens]{};
    ActView dn[kTokens]{};
    void load_down(int t,const void* raw) noexcept {down[t]->load(raw);dn[t]=down[t]->view();}
    bool gate_up(int m,float* const* out,int r0,int r1) const noexcept {
        return lease&&iq4::gate_up(isa,lease->matrix(0),lease->matrix(1),gu,m,out,r0,r1);
    }
    bool down_rows(int m,float* const* out,int r0,int r1) const noexcept {
        return lease&&iq4::rows(isa,lease->matrix(2),dn,m,out,r0,r1);
    }
};
}
namespace strata::kernels::cpu {
struct NativeFmt;
// Engine-facing glue is defined only by the supported native CPU build.
iq4::Isa native_iq4_isa() noexcept;
bool native_iq4_eligible(const NativeFmt&) noexcept;
void native_iq4_admit(iq4::Cache&,uint64_t,const NativeFmt&,const uint8_t*);
void native_quant_act_iq4(const NativeFmt&,const float*,void*,iq4::Activation&);
void native_quant_h_iq4(const NativeFmt&,const float*,void*,iq4::Job&,int token);
void native_iq4_gu_rows(const iq4::Job&,int,float* const*,int,int);
void native_iq4_down_rows(const iq4::Job&,int,float* const*,int,int);
}
