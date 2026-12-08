#include "strata/quant/fp16.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {
constexpr int kNff = 640;
constexpr int kMaxTokens = 8;
constexpr int kBlock = 32;
constexpr int kQ8_0 = 8;
constexpr int kQ8_1 = 9;

struct block_q8_0 { uint16_t d; int8_t qs[32]; };
struct block_q8_1 { uint16_t d; uint16_t s; int8_t qs[32]; };
static_assert(sizeof(block_q8_0) == 34);
static_assert(sizeof(block_q8_1) == 36);

[[noreturn]] void fail(const char* what) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::abort();
}
void require(bool ok, const char* what) { if (!ok) fail(what); }

// Verbatim arithmetic from engine/src/quant/act_ref.cpp @ 07382b234:
// q8_0_ref lines 21-44 and q8_1_ref lines 46-79.
void q8_0_ref(const float* x, block_q8_0* y, int64_t k) {
    if (k % 32 != 0) fail("Q8_0 non-block length");
    const int nb = (int)(k / 32);
    for (int i = 0; i < nb; ++i) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float v = x[i*32 + j];
            amax = (amax > fabsf(v)) ? amax : fabsf(v);
        }
        const float d = amax / ((1 << 7) - 1);
        const float id = d ? 1.0f/d : 0.0f;
        y[i].d = strata::quant::fp32_to_fp16(d);
        for (int j = 0; j < 32; ++j) {
            const float x0 = x[i*32 + j]*id;
            y[i].qs[j] = (int8_t) roundf(x0);
        }
    }
}
void q8_1_ref(const float* x, block_q8_1* y, int64_t k) {
    if (k % 32 != 0) fail("Q8_1 non-block length");
    const int nb = (int)(k / 32);
    for (int i = 0; i < nb; ++i) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float v = x[i*32 + j];
            amax = (amax > fabsf(v)) ? amax : fabsf(v);
        }
        const float d = amax / ((1 << 7) - 1);
        const float id = d ? 1.0f/d : 0.0f;
        y[i].d = strata::quant::fp32_to_fp16(d);
        int sum = 0;
        for (int j = 0; j < 16; ++j) {
            const float v0 = x[i*32 + j]*id;
            const float v1 = x[i*32 + 16 + j]*id;
            y[i].qs[j] = (int8_t) roundf(v0);
            y[i].qs[16 + j] = (int8_t) roundf(v1);
            sum += y[i].qs[j];
            sum += y[i].qs[16 + j];
        }
        y[i].s = strata::quant::fp32_to_fp16(sum*d);
    }
}

// x86_act.inc @ 07382b234 (blob 5f9ae4d349ee6b3f96d7efb71760f5a7d2604aee):
// maxAbs/127, 127/maxAbs and _MM_ROUND_NEAREST (ties-to-even).
enum class QuantContract { GenericRoundf, Avx2RoundEven };
struct NativeFmt { int d_act; int n_ff; bool had_d; QuantContract contract; };
struct Tr { void (*from_float)(const float*, void*, int64_t); };
void q8_0_from_float(const float* x, void* y, int64_t n) {
    q8_0_ref(x, static_cast<block_q8_0*>(y), n);
}
void q8_1_from_float(const float* x, void* y, int64_t n) {
    q8_1_ref(x, static_cast<block_q8_1*>(y), n);
}
int round_to_even(float x) {
    const float ax = std::fabs(x), lo = std::floor(ax), frac = ax - lo;
    int q = (int)lo;
    if (frac > 0.5f || (frac == 0.5f && (q & 1))) ++q;
    return std::signbit(x) ? -q : q;
}
void q8_0_avx2_contract(const float* x, block_q8_0* y, int64_t k) {
    for (int i=0;i<k/32;++i) {
        float amax=0.0f;
        for(int j=0;j<32;++j) amax=(std::max)(amax,std::fabs(x[i*32+j]));
        const float d=amax/127.0f, id=amax!=0.0f?127.0f/amax:0.0f;
        y[i].d=strata::quant::fp32_to_fp16(d);
        for(int j=0;j<32;++j) y[i].qs[j]=(int8_t)round_to_even(x[i*32+j]*id);
    }
}
void q8_1_avx2_contract(const float* x, block_q8_1* y, int64_t k) {
    for(int i=0;i<k/32;++i) {
        float amax=0.0f;
        for(int j=0;j<32;++j) amax=(std::max)(amax,std::fabs(x[i*32+j]));
        const float d=amax/127.0f, id=amax!=0.0f?127.0f/amax:0.0f;
        y[i].d=strata::quant::fp32_to_fp16(d);
        int sum=0;
        for(int j=0;j<16;++j) {
            y[i].qs[j]=(int8_t)round_to_even(x[i*32+j]*id);
            y[i].qs[16+j]=(int8_t)round_to_even(x[i*32+16+j]*id);
            sum+=y[i].qs[j]; sum+=y[i].qs[16+j];
        }
        y[i].s=strata::quant::fp32_to_fp16(sum*d);
    }
}
void q8_0_avx2_from_float(const float*x,void*y,int64_t n){q8_0_avx2_contract(x,static_cast<block_q8_0*>(y),n);}
void q8_1_avx2_from_float(const float*x,void*y,int64_t n){q8_1_avx2_contract(x,static_cast<block_q8_1*>(y),n);}
Tr traits(int type, QuantContract contract) {
    if(contract==QuantContract::Avx2RoundEven) {
        if(type==kQ8_0)return {q8_0_avx2_from_float};
        if(type==kQ8_1)return {q8_1_avx2_from_float};
    } else {
        if(type==kQ8_0)return {q8_0_from_float};
        if(type==kQ8_1)return {q8_1_from_float};
    }
    fail("unsupported activation type");
}

// Exact relevant branch of native_quant_h in native_expert.cpp @ 07382b234, lines 527-538.
// These fixtures have no Hadamard, act-dump, or Q8_K path; Q8_0/Q8_1 fall through to traits().from_float.
void native_quant_h(const NativeFmt& f, const float* h, void* dst) {
    if (f.had_d) fail("fixture must not enable Hadamard");
    const bool act_dump_on = false;
    const bool q8k_avx2 = false, q8k_avx1 = false;
    if (act_dump_on) fail("fixture must not enable act dump");
    if (q8k_avx2) fail("unexpected Q8_K AVX2 branch");
    if (q8k_avx1) fail("unexpected Q8_K AVX1 branch");
    // native_expert.cpp:527-538 at 07382b234; Q8_0/Q8_1 fall through traits().from_float.
    traits(f.d_act, f.contract).from_float(h, dst, f.n_ff);
}

// Baseline SplitBufMulti::ff producer arithmetic: exact SwiGLU expression used by
// tq_cpu.cpp @ 07382b234 lines 333-336 and native_expert.cpp lines 785-787.
void native_gu_rows(const float* gate, const float* up, int nt, float* const* ff, int r0, int r1) {
    for (int t = 0; t < nt; ++t) {
        for (int r = r0; r < r1; ++r) {
            const float g = gate[(size_t)t*kNff + (size_t)r];
            const float u = up[(size_t)t*kNff + (size_t)r];
            ff[t][r] = (g / (1.f + std::exp(-g))) * u;
        }
    }
}

size_t row_bytes(int type, int rows) {
    return (size_t)(rows / kBlock) * (type == kQ8_0 ? sizeof(block_q8_0) : sizeof(block_q8_1));
}

// The compact 64-row fused producer mirrors native_gu_quant_rows(): calculate the same SwiGLU
// into a bounded scratch tile, then call the same per-type from_float quantizer on whole Q8 blocks.
void native_gu_quant_rows(const NativeFmt& f, const float* gate, const float* up, int nt,
                          void* const* hq, int r0, int r1) {
    alignas(64) float tmp[64];
    const Tr q = traits(f.d_act, f.contract);
    for (int first = r0; first < r1; first += 64) {
        const int count = (std::min)(64, r1 - first);
        for (int t = 0; t < nt; ++t) {
            for (int i = 0; i < count; ++i) {
                const int r = first + i;
                const float g = gate[(size_t)t*kNff + (size_t)r];
                const float u = up[(size_t)t*kNff + (size_t)r];
                tmp[i] = (g / (1.f + std::exp(-g))) * u;
            }
            auto* dst = static_cast<uint8_t*>(hq[t]) + row_bytes(f.d_act, first);
            q.from_float(tmp, dst, count);
        }
    }
}

enum class Pattern { Zero, Extreme, Negative, Subnormal, SymmetricBoundary, Mixed };
const char* pattern_name(Pattern p) {
    switch (p) {
        case Pattern::Zero: return "zero";
        case Pattern::Extreme: return "extreme";
        case Pattern::Negative: return "negative";
        case Pattern::Subnormal: return "subnormal";
        case Pattern::SymmetricBoundary: return "symmetric-boundary";
        case Pattern::Mixed: return "mixed";
    }
    return "unknown";
}

void fill_case(Pattern pattern, int nt, std::vector<float>& gate, std::vector<float>& up) {
    gate.resize((size_t)nt*kNff);
    up.resize((size_t)nt*kNff);
    const float silu1 = 1.0f / (1.0f + std::exp(-1.0f));
    const float denorm = std::numeric_limits<float>::denorm_min();
    const float maxf = std::numeric_limits<float>::max();
    for (int t = 0; t < nt; ++t) {
        for (int r = 0; r < kNff; ++r) {
            const size_t i = (size_t)t*kNff + (size_t)r;
            switch (pattern) {
                case Pattern::Zero:
                    gate[i] = 0.0f; up[i] = 0.0f; break;
                case Pattern::Extreme:
                    if ((r & 3) == 0) { gate[i] = 80.0f; up[i] = 1.0e30f; }
                    else if ((r & 3) == 1) { gate[i] = -80.0f; up[i] = 1.0e30f; }
                    else if ((r & 3) == 2) { gate[i] = maxf; up[i] = 1.0f; }
                    else { gate[i] = -maxf; up[i] = 1.0f; }
                    break;
                case Pattern::Negative:
                    gate[i] = -0.125f - float((r * 7 + t * 3) % 127) * 0.25f;
                    up[i] = -0.03125f - float((r * 11 + t) % 97) * 0.125f;
                    break;
                case Pattern::Subnormal:
                    gate[i] = 1.0f;
                    up[i] = (r & 1) ? -denorm * float(1 + (r % 7)) : denorm * float(1 + (r % 7));
                    break;
                case Pattern::SymmetricBoundary: {
                    gate[i] = 1.0f;
                    if ((r % 32) == 0) up[i] = 1.0f / silu1; // fixes each block's amax at exactly 1
                    else {
                        const int k = 1 + ((r * 5 + t * 3) % 125);
                        const float tie = (float(k) + 0.5f) / 127.0f;
                        const float near = ((r + t) & 1) ? std::nextafter(tie, INFINITY)
                                                        : std::nextafter(tie, -INFINITY);
                        const float signed_target = ((r + t) & 2) ? -near : near;
                        up[i] = signed_target / silu1;
                    }
                    break;
                }
                case Pattern::Mixed:
                    gate[i] = float(((r * 19 + t * 13) % 241) - 120) * 0.0625f;
                    up[i] = float(((r * 23 + t * 17) % 255) - 127) * 0.03125f;
                    break;
            }
        }
    }
}

bool run_case(int type, QuantContract contract, Pattern pattern, int nt, int slices) {
    NativeFmt fmt{type, kNff, false, contract};
    std::vector<float> gate, up;
    fill_case(pattern, nt, gate, up);
    std::vector<float> split_ff((size_t)nt*kNff);
    float* ff[kMaxTokens]{};
    for (int t = 0; t < nt; ++t) ff[t] = split_ff.data() + (size_t)t*kNff;
    native_gu_rows(gate.data(), up.data(), nt, ff, 0, kNff);

    const size_t bytes_per_token = row_bytes(type, kNff);
    std::vector<uint8_t> reference((size_t)nt*bytes_per_token);
    std::vector<uint8_t> fused((size_t)nt*bytes_per_token, 0xa5);
    void* dst[kMaxTokens]{};
    for (int t = 0; t < nt; ++t) {
        dst[t] = fused.data() + (size_t)t*bytes_per_token;
        native_quant_h(fmt, ff[t], reference.data() + (size_t)t*bytes_per_token);
    }

    for (int p = 0; p < slices; ++p) {
        const int r0 = kNff*p/slices;
        const int r1 = kNff*(p+1)/slices;
        if (r0 % 32 || r1 % 32) fail("test slice is not Q8-block aligned");
        native_gu_quant_rows(fmt, gate.data(), up.data(), nt, dst, r0, r1);
    }
    const bool equal = std::memcmp(reference.data(), fused.data(), (size_t)nt*bytes_per_token) == 0;
    if (!equal) {
        std::fprintf(stderr, "MISMATCH type=%d pattern=%s nt=%d slices=%d\n", type, pattern_name(pattern), nt, slices);
        return false;
    }
    return true;
}
}

int main() {
    constexpr std::array<Pattern,6> patterns = {Pattern::Zero, Pattern::Extreme, Pattern::Negative,
        Pattern::Subnormal, Pattern::SymmetricBoundary, Pattern::Mixed};
    constexpr std::array<int,3> slice_counts = {1,10,20};
    int cases = 0;
    for (int type : {kQ8_0,kQ8_1}) {
        for (QuantContract contract : {QuantContract::GenericRoundf, QuantContract::Avx2RoundEven}) {
            for (Pattern pattern : patterns) {
                for (int nt = 1; nt <= kMaxTokens; ++nt) {
                    for (int slices : slice_counts) {
                        require(run_case(type, contract, pattern, nt, slices), "fused quant bytes must match native_quant_h");
                        ++cases;
                    }
                }
            }
        }
    }
    std::printf("PASS SwiGLU+native_quant_h Q8_0(34B)/Q8_1(36B): Generic roundf + AVX2 ties-even, n_ff=640, nt=1..8, 6 edge patterns, 3 aligned slice layouts, %d byte-exact memcmp cases\\n", cases);
}
