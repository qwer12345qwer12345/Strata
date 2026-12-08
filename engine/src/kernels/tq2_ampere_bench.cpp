// Independent TQ2_T SM86 CUDA Graph parity and shape sweep. Exit 77 without an SM86 GPU.
#include "strata/kernels/iq_kernels.hpp"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-common-tq.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;
namespace {
constexpr int H = 2560, F = 640, CHECK_ITERS = 3, SCAN_ITERS = 40;

bool cuda_ok(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "tq2_ampere_bench: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}
template<class T> bool alloc_device(T** p, size_t n, const char* what) {
    return cuda_ok(cudaMalloc(reinterpret_cast<void**>(p), n), what);
}
void set_env(const char* key, const char* value) {
#if defined(_WIN32)
    (void) _putenv_s(key, value ? value : "");
#else
    if (value) (void) setenv(key, value, 1);
    else (void) unsetenv(key);
#endif
}
struct Graph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ~Graph() { if (exec) (void) cudaGraphExecDestroy(exec); if (graph) (void) cudaGraphDestroy(graph); }
};
struct Case {
    int nt = 0, groups = 1, grid_groups = 1;
    K::NativeExpertLayout L{};
    size_t scratch_bytes = 0, fa = 0;
    void* blob = nullptr;
    unsigned long long* grp_ptr = nullptr;
    int32_t *grp_start = nullptr, *n_groups = nullptr, *ent_dst = nullptr, *ent_tok = nullptr;
    float *x = nullptr, *h = nullptr, *out = nullptr;
    block_q8_1 *xq = nullptr, *hq = nullptr;
    void* scratch = nullptr;
    cudaStream_t stream = nullptr;
    ~Case() {
        if (out) (void) cudaFree(out); if (scratch) (void) cudaFree(scratch);
        if (hq) (void) cudaFree(hq); if (h) (void) cudaFree(h);
        if (xq) (void) cudaFree(xq); if (x) (void) cudaFree(x);
        if (ent_tok) (void) cudaFree(ent_tok); if (ent_dst) (void) cudaFree(ent_dst);
        if (n_groups) (void) cudaFree(n_groups); if (grp_start) (void) cudaFree(grp_start);
        if (grp_ptr) (void) cudaFree(grp_ptr); if (blob) (void) cudaFree(blob);
        if (stream) (void) cudaStreamDestroy(stream);
    }
};
bool make_case(int nt, Case& c) {
    c.nt = nt;
    c.L = K::native_expert_layout(144, 144, H, F);
    if (sizeof(block_tq2_t) != 34 || c.L.gu_row != 20u * sizeof(block_tq2_t) ||
        c.L.d_row != 5u * sizeof(block_tq2_t) || c.L.bytes % sizeof(block_tq2_t) != 0) {
        std::fprintf(stderr, "TQ2_T layout mismatch: gu_row=%zu down_row=%zu blob=%zu block=%zu\n",
                     c.L.gu_row, c.L.d_row, c.L.bytes, sizeof(block_tq2_t));
        return false;
    }
    c.scratch_bytes = K::native_expert_scratch_bytes(nt, F);
    c.fa = ((size_t) nt * F * sizeof(float) + 255) & ~(size_t) 255;
    std::mt19937 rng(0x3080u + (unsigned) nt);
    std::uniform_int_distribution<unsigned> byte(0, 255);
    std::uniform_real_distribution<float> val(-1.0f, 1.0f);
    std::vector<uint8_t> weights(c.L.bytes);
    auto* blocks = reinterpret_cast<block_tq2_t*>(weights.data());
    for (size_t i = 0; i < c.L.bytes / sizeof(block_tq2_t); ++i) {
        blocks[i].d = 0x3c00;
        for (size_t j = 0; j < sizeof(blocks[i].qs); ++j) blocks[i].qs[j] = (uint8_t) byte(rng);
    }
    std::vector<float> hx((size_t) nt * H), hh((size_t) nt * F);
    for (float& v : hx) v = val(rng);
    for (float& v : hh) v = val(rng);
    std::vector<int32_t> ids((size_t) nt);
    for (int i = 0; i < nt; ++i) ids[(size_t) i] = i;
    const int32_t starts[2] = {0, nt}, groups = 1;
    if (!cuda_ok(cudaStreamCreate(&c.stream), "stream create") ||
        !alloc_device(&c.blob, c.L.bytes, "blob alloc") ||
        !alloc_device(&c.grp_ptr, sizeof(unsigned long long), "grp_ptr alloc") ||
        !alloc_device(&c.grp_start, 2 * sizeof(int32_t), "grp_start alloc") ||
        !alloc_device(&c.n_groups, sizeof(int32_t), "n_groups alloc") ||
        !alloc_device(&c.ent_dst, (size_t) nt * sizeof(int32_t), "ent_dst alloc") ||
        !alloc_device(&c.ent_tok, (size_t) nt * sizeof(int32_t), "ent_tok alloc") ||
        !alloc_device(&c.x, hx.size() * sizeof(float), "x alloc") ||
        !alloc_device(&c.xq, (size_t) nt * (H / 32) * sizeof(block_q8_1), "xq alloc") ||
        !alloc_device(&c.h, hh.size() * sizeof(float), "h alloc") ||
        !alloc_device(&c.hq, (size_t) nt * (F / 32) * sizeof(block_q8_1), "hq alloc") ||
        !alloc_device(&c.scratch, c.scratch_bytes, "scratch alloc") ||
        !alloc_device(&c.out, (size_t) nt * H * sizeof(float), "out alloc")) return false;
    const unsigned long long blob_addr = reinterpret_cast<unsigned long long>(c.blob);
    if (!cuda_ok(cudaMemcpy(c.blob, weights.data(), weights.size(), cudaMemcpyHostToDevice), "copy weights") ||
        !cuda_ok(cudaMemcpy(c.grp_ptr, &blob_addr, sizeof(blob_addr), cudaMemcpyHostToDevice), "copy grp_ptr") ||
        !cuda_ok(cudaMemcpy(c.grp_start, starts, sizeof(starts), cudaMemcpyHostToDevice), "copy grp_start") ||
        !cuda_ok(cudaMemcpy(c.n_groups, &groups, sizeof(groups), cudaMemcpyHostToDevice), "copy n_groups") ||
        !cuda_ok(cudaMemcpy(c.ent_dst, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "copy ent_dst") ||
        !cuda_ok(cudaMemcpy(c.ent_tok, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "copy ent_tok") ||
        !cuda_ok(cudaMemcpy(c.x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "copy x") ||
        !cuda_ok(cudaMemcpy(c.h, hh.data(), hh.size() * sizeof(float), cudaMemcpyHostToDevice), "copy h")) return false;
    K::quantize_q8_1_rows(c.x, nt, H, c.xq, c.stream);
    K::quantize_q8_1_rows(c.h, nt, F, c.hq, c.stream);
    return cuda_ok(cudaMemcpyAsync((uint8_t*) c.scratch + 3 * c.fa, c.hq,
                                   (size_t) nt * (F / 32) * sizeof(block_q8_1),
                                   cudaMemcpyDeviceToDevice, c.stream), "seed hq");
}
bool capture(Case& c, int phase, Graph& g) {
    K::native_expert_set_mode(-1, phase);
    if (!cuda_ok(cudaStreamBeginCapture(c.stream, cudaStreamCaptureModeGlobal), "begin capture")) return false;
    K::native_expert_grouped(c.L, c.grp_ptr, c.grp_start, c.n_groups, c.ent_dst, c.ent_tok,
                             c.groups, c.nt, c.xq, c.scratch, c.out, c.stream, c.grid_groups);
    if (!cuda_ok(cudaStreamEndCapture(c.stream, &g.graph), "end capture")) return false;
    return cuda_ok(cudaGraphInstantiate(&g.exec, g.graph, nullptr, nullptr, 0), "graph instantiate");
}
bool launch(const Graph& g, Case& c) { return cuda_ok(cudaGraphLaunch(g.exec, c.stream), "graph launch"); }
bool wait_stream(Case& c) {
    cudaEvent_t done = nullptr;
    if (!cuda_ok(cudaEventCreate(&done), "create completion event")) return false;
    bool ok = cuda_ok(cudaEventRecord(done, c.stream), "record completion event");
    if (ok) {
        cudaError_t e;
        do { e = cudaEventQuery(done); } while (e == cudaErrorNotReady);
        ok = cuda_ok(e, "query completion event");
    }
    (void) cudaEventDestroy(done);
    return ok;
}


bool capture_down_bench(Case& c, int rows, int sw, int nt, const void* hq, Graph& g) {
    if (!cuda_ok(cudaStreamBeginCapture(c.stream, cudaStreamCaptureModeGlobal), "begin direct down capture")) return false;
    const bool launched = K::native_expert_tq2_gpu_bench_launch_down_rows(
        rows, sw, nt, 1, c.grp_ptr, c.grp_start, c.n_groups, c.ent_dst, hq, c.L, c.out, c.stream);
    if (!launched) {
        (void) cudaStreamEndCapture(c.stream, &g.graph);
        return false;
    }
    if (!cuda_ok(cudaStreamEndCapture(c.stream, &g.graph), "end direct down capture")) return false;
    return cuda_ok(cudaGraphInstantiate(&g.exec, g.graph, nullptr, nullptr, 0), "direct down graph instantiate");
}
bool capture_down_dispatch(Case& c, int nt, const void* hq, Graph& g) {
    if (!cuda_ok(cudaStreamBeginCapture(c.stream, cudaStreamCaptureModeGlobal), "begin dispatch down capture")) return false;
    const bool launched = K::native_expert_tq2_gpu_bench_launch_down_dispatch(
        1, nt, c.grp_ptr, c.grp_start, c.n_groups, c.ent_dst, hq, c.L, c.out, c.stream);
    if (!launched) {
        (void) cudaStreamEndCapture(c.stream, &g.graph);
        return false;
    }
    if (!cuda_ok(cudaStreamEndCapture(c.stream, &g.graph), "end dispatch down capture")) return false;
    return cuda_ok(cudaGraphInstantiate(&g.exec, g.graph, nullptr, nullptr, 0), "dispatch down graph instantiate");
}
bool capture_down_baseline(Case& c, const void* hq, Graph& g) {
    if (!cuda_ok(cudaStreamBeginCapture(c.stream, cudaStreamCaptureModeGlobal), "begin baseline down capture")) return false;
    const bool launched = K::native_expert_tq2_gpu_bench_launch_down_baseline(
        1, c.grp_ptr, c.grp_start, c.n_groups, c.ent_dst, hq, c.L, c.out, c.stream);
    if (!launched) {
        (void) cudaStreamEndCapture(c.stream, &g.graph);
        return false;
    }
    if (!cuda_ok(cudaStreamEndCapture(c.stream, &g.graph), "end baseline down capture")) return false;
    return cuda_ok(cudaGraphInstantiate(&g.exec, g.graph, nullptr, nullptr, 0), "baseline down graph instantiate");
}

bool time_graph(const Graph& g, Case& c, int iters, float& us, int& executions) {
    constexpr int warmup = 2;
    for (int i = 0; i < warmup; ++i) if (!launch(g, c)) return false;
    cudaEvent_t start = nullptr, stop = nullptr;
    if (!cuda_ok(cudaEventCreate(&start), "create start event")) return false;
    if (!cuda_ok(cudaEventCreate(&stop), "create stop event")) {
        (void) cudaEventDestroy(start);
        return false;
    }
    bool ok = cuda_ok(cudaEventRecord(start, c.stream), "record start");
    for (int i = 0; ok && i < iters; ++i) ok = launch(g, c);
    if (ok) ok = cuda_ok(cudaEventRecord(stop, c.stream), "record stop");
    if (ok) {
        cudaError_t e;
        do { e = cudaEventQuery(stop); } while (e == cudaErrorNotReady);
        ok = cuda_ok(e, "query stop event");
    }
    float ms = 0.0f;
    if (ok) ok = cuda_ok(cudaEventElapsedTime(&ms, start, stop), "elapsed time");
    if (ok) us = ms * 1000.0f / (float) iters;
    executions = 1 + warmup + iters;
    (void) cudaEventDestroy(start); (void) cudaEventDestroy(stop);
    return ok;
}
struct Err { double max_abs = 0.0, relative_rms = 0.0; };
Err compare(const std::vector<float>& a, const std::vector<float>& b) {
    Err e; double d2 = 0.0, a2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if(!std::isfinite(a[i]) || !std::isfinite(b[i]) || (a[i]==b[i] && std::memcmp(&a[i],&b[i],sizeof(float))!=0)) return {INFINITY,INFINITY};
        const double d = (double) b[i] - (double) a[i];
        e.max_abs = std::max(e.max_abs, std::fabs(d)); d2 += d * d; a2 += (double) a[i] * a[i];
    }
    e.relative_rms = std::sqrt(d2 / std::max(a2, 1.0e-30));
    return e;
}
void print_attr(const char* n,const K::NativeExpertTq2GpuKernelAttributes& a) {
    std::printf("%s numRegs=%d localSizeBytes=%d sharedSizeBytes=%d maxThreads=%d",
        n,a.registers_per_thread,a.local_bytes_per_thread,a.shared_bytes_per_block,a.max_threads_per_block);
}
bool resource_gate(int kernel,int rows,int sw,int nt,const char* name) {
    K::NativeExpertTq2GpuKernelAttributes a{};
    const bool queried=K::native_expert_tq2_gpu_kernel_attributes(kernel,rows,sw,nt,&a);
    print_attr(name,a);
    const bool pass=queried&&a.registers_per_thread<=64&&a.local_bytes_per_thread==0;
    std::printf(" R=%d SW=%d NT=%d resource=%s\n",rows,sw,nt,pass?"PASS":"FAIL");
    return pass;
}
bool poison(Case& c,void* ptr,size_t bytes) {
    return cuda_ok(cudaMemsetAsync(ptr,0xff,bytes,c.stream),"poison output");
}
bool run_gu(Case& c,int iters) {
    const size_t bytes=(size_t)c.nt*F*sizeof(float);
    std::vector<float> bg((size_t)c.nt*F),bu(bg.size()),og(bg.size()),ou(bg.size());
    Graph base,counted,opt;
    if(!resource_gate(4,1,8,c.nt,"raw-GU")) return false;
    set_env("STRATA_TQ2_GPU_GU_PAIR","0"); set_env("STRATA_TQ2_GPU_DOWN_ROWS","0");
    K::native_expert_tq2_gpu_set_decode_counting(false); K::native_expert_tq2_gpu_reset_stats();
    if(!poison(c,c.scratch,c.fa+bytes)||!capture(c,3,base)||!launch(base,c)||!wait_stream(c)||
       !cuda_ok(cudaMemcpy(bg.data(),c.scratch,bytes,cudaMemcpyDeviceToHost),"baseline gate")||
       !cuda_ok(cudaMemcpy(bu.data(),(uint8_t*)c.scratch+c.fa,bytes,cudaMemcpyDeviceToHost),"baseline up")) return false;
    float bt=0; int be=0;
    if(!time_graph(base,c,iters,bt,be)) return false;
    set_env("STRATA_TQ2_GPU_GU_PAIR","1");
    K::native_expert_tq2_gpu_set_decode_counting(true); K::native_expert_tq2_gpu_reset_stats();
    if(!poison(c,c.scratch,c.fa+bytes)||!capture(c,3,counted)||!launch(counted,c)||!wait_stream(c)||
       !cuda_ok(cudaMemcpy(og.data(),c.scratch,bytes,cudaMemcpyDeviceToHost),"counted gate")||
       !cuda_ok(cudaMemcpy(ou.data(),(uint8_t*)c.scratch+c.fa,bytes,cudaMemcpyDeviceToHost),"counted up")) return false;
    const auto st=K::native_expert_tq2_gpu_stats();
    K::native_expert_tq2_gpu_set_decode_counting(false);
    const Err eg=compare(bg,og),eu=compare(bu,ou);
    const uint64_t expected=(uint64_t)c.nt*2*640*20;
    const bool counts=st.gu_pair_launches==1&&st.gu_pair_fallback_launches==0&&
        st.gu_pair_entries==(uint64_t)c.nt&&st.gu_weight_decodes==expected;
    if(!poison(c,c.scratch,c.fa+bytes)||!capture(c,3,opt)||!launch(opt,c)||!wait_stream(c)) return false;
    float ot=0; int oe=0;
    if(!time_graph(opt,c,iters,ot,oe)) return false;
    K::NativeExpertTq2GpuKernelAttributes base_attr{},opt_attr{};
    const bool attrs=K::native_expert_tq2_gpu_kernel_attributes(0,1,8,c.nt,&base_attr)&&
                     K::native_expert_tq2_gpu_kernel_attributes(4,1,8,c.nt,&opt_attr);
    const bool pass=counts&&attrs&&opt_attr.registers_per_thread<=64&&opt_attr.local_bytes_per_thread==0&&
        eg.max_abs==0&&eu.max_abs==0&&eg.relative_rms==0&&eu.relative_rms==0;
    std::printf("GU_RAW nt=%d base=%.3fus one_pass=%.3fus speedup=%.3fx gate(max_abs_diff=%.9g relative_rms=%.9g) up(max_abs_diff=%.9g relative_rms=%.9g) weight_decodes=%llu/%llu ",
        c.nt,bt,ot,ot>0?bt/ot:0.0f,eg.max_abs,eg.relative_rms,eu.max_abs,eu.relative_rms,
        (unsigned long long)st.gu_weight_decodes,(unsigned long long)expected);
    print_attr("raw",opt_attr); std::printf(" %s\n",pass?"PASS":"FAIL");
    return pass;
}
bool run_fused_gu(Case& c,int iters) {
    const size_t bytes=(size_t)c.nt*(F/32)*sizeof(block_q8_1);
    std::vector<uint8_t> base(bytes),fused(bytes);
    void* hq=(uint8_t*)c.scratch+3*c.fa;
    Graph baseline,counted,opt;
    if(!resource_gate(1,1,8,c.nt,"fused-GU")) return false;
    set_env("STRATA_TQ2_GPU_GU_PAIR","0"); set_env("STRATA_TQ2_GPU_DOWN_ROWS","0");
    K::native_expert_tq2_gpu_set_decode_counting(false); K::native_expert_tq2_gpu_reset_stats();
    if(!poison(c,hq,bytes)||!capture(c,1,baseline)||!launch(baseline,c)||!wait_stream(c)||
       !cuda_ok(cudaMemcpy(base.data(),hq,bytes,cudaMemcpyDeviceToHost),"baseline hq")) return false;
    float bt=0,ot=0; int be=0,oe=0;
    if(!time_graph(baseline,c,iters,bt,be)) return false;
    set_env("STRATA_TQ2_GPU_GU_PAIR","1");
    K::native_expert_tq2_gpu_set_decode_counting(true); K::native_expert_tq2_gpu_reset_stats();
    if(!poison(c,hq,bytes)||!capture(c,1,counted)||!launch(counted,c)||!wait_stream(c)||
       !cuda_ok(cudaMemcpy(fused.data(),hq,bytes,cudaMemcpyDeviceToHost),"counted fused hq")) return false;
    const auto st=K::native_expert_tq2_gpu_stats();
    K::native_expert_tq2_gpu_set_decode_counting(false);
    const uint64_t expected=(uint64_t)c.nt*2*640*20;
    bool exact=base==fused;
    for(size_t i=0;i<bytes;i+=sizeof(block_q8_1)) {
        bool all_ff=true;
        for(size_t j=0;j<sizeof(block_q8_1);++j) all_ff=all_ff&&fused[i+j]==0xff;
        if(all_ff) exact=false;
    }
    const bool counts=st.gu_pair_launches==1&&st.gu_pair_fallback_launches==0&&
        st.gu_pair_entries==(uint64_t)c.nt&&st.gu_weight_decodes==expected;
    if(!poison(c,hq,bytes)||!capture(c,1,opt)||!launch(opt,c)||!wait_stream(c)||!time_graph(opt,c,iters,ot,oe)) return false;
    K::NativeExpertTq2GpuKernelAttributes attr{};
    const bool attrs=K::native_expert_tq2_gpu_kernel_attributes(1,1,8,c.nt,&attr);
    const bool pass=exact&&counts&&attrs&&attr.registers_per_thread<=64&&attr.local_bytes_per_thread==0;
    std::printf("GU_FUSED nt=%d base=%.3fus fused=%.3fus speedup=%.3fx q8_1_byte_exact=%d weight_decodes=%llu/%llu ",
        c.nt,bt,ot,ot>0?bt/ot:0.0f,(int)exact,(unsigned long long)st.gu_weight_decodes,(unsigned long long)expected);
    print_attr("fused",attr); std::printf(" %s\n",pass?"PASS":"FAIL");
    return pass;
}
bool down_shape_supported(int rows,int sw,int nt) {
    const int budget=(sw==8?2:1)*rows*nt+34;
    if(budget>64) return false;
    if(rows==2&&sw==8) return nt<=6;
    if(rows==2) return true;
    if(sw==8) return nt<=3;
    return nt<=6;
}
bool run_down(Case& c,int rows,int sw,int iters) {
    const size_t bytes=(size_t)c.nt*H*sizeof(float);
    std::vector<float> baseline_out((size_t)c.nt*H),count_out(baseline_out.size()),tuned_out(baseline_out.size());
    Graph prep,baseline,counted,tuned;
    if(!down_shape_supported(rows,sw,c.nt)||!resource_gate(3,rows,sw,c.nt,"tuned-Down")) return false;
    set_env("STRATA_TQ2_GPU_GU_PAIR","0"); set_env("STRATA_TQ2_GPU_DOWN_ROWS","0");
    set_env("STRATA_TQ2_GPU_DOWN_SUBWARP","8");
    K::native_expert_tq2_gpu_set_decode_counting(false); K::native_expert_tq2_gpu_reset_stats();
    if(!capture(c,1,prep)||!launch(prep,c)||!wait_stream(c)) return false;
    const void* hq=(const uint8_t*)c.scratch+3*c.fa;
    if(!poison(c,c.out,bytes)||!capture_down_baseline(c,hq,baseline)||!launch(baseline,c)||!wait_stream(c)||
       !cuda_ok(cudaMemcpy(baseline_out.data(),c.out,bytes,cudaMemcpyDeviceToHost),"baseline down")) return false;
    float bt=0,tt=0; int be=0,te=0;
    if(!time_graph(baseline,c,iters,bt,be)) return false;
    char rb[8],sb[8]; std::snprintf(rb,sizeof(rb),"%d",rows); std::snprintf(sb,sizeof(sb),"%d",sw);
    set_env("STRATA_TQ2_GPU_DOWN_ROWS",rb); set_env("STRATA_TQ2_GPU_DOWN_SUBWARP",sb);
    K::native_expert_tq2_gpu_set_decode_counting(true); K::native_expert_tq2_gpu_reset_stats();
    if(!poison(c,c.out,bytes)||!capture_down_dispatch(c,c.nt,hq,counted)||!launch(counted,c)||!wait_stream(c)||
       !cuda_ok(cudaMemcpy(count_out.data(),c.out,bytes,cudaMemcpyDeviceToHost),"counted down")) return false;
    const auto st=K::native_expert_tq2_gpu_stats();
    K::native_expert_tq2_gpu_set_decode_counting(false);
    const uint64_t expected=(uint64_t)H*5;
    const Err ec=compare(baseline_out,count_out);
    const bool counts=st.down_rows_launches==1&&st.down_rows_fallback_launches==0&&
        st.down_rows_entries==(uint64_t)c.nt&&st.down_weight_decodes==expected;
    if(!poison(c,c.out,bytes)||!capture_down_dispatch(c,c.nt,hq,tuned)||!launch(tuned,c)||!wait_stream(c)||
       !cuda_ok(cudaMemcpy(tuned_out.data(),c.out,bytes,cudaMemcpyDeviceToHost),"tuned down")||
       !time_graph(tuned,c,iters,tt,te)) return false;
    const Err e=compare(baseline_out,tuned_out);
    K::NativeExpertTq2GpuKernelAttributes attr{};
    const bool attrs=K::native_expert_tq2_gpu_kernel_attributes(3,rows,sw,c.nt,&attr);
    const bool pass=counts&&ec.max_abs==0&&ec.relative_rms==0&&e.max_abs==0&&e.relative_rms==0&&
        attrs&&attr.registers_per_thread<=64&&attr.local_bytes_per_thread==0;
    std::printf("DOWN nt=%d R=%d SW=%d base=%.3fus tuned=%.3fus speedup=%.3fx max_abs_diff=%.9g relative_rms=%.9g weight_decodes=%llu/%llu ",
        c.nt,rows,sw,bt,tt,tt>0?bt/tt:0.0f,e.max_abs,e.relative_rms,
        (unsigned long long)st.down_weight_decodes,(unsigned long long)expected);
    print_attr("tuned",attr); std::printf(" %s\n",pass?"PASS":"FAIL");
    return pass;
}
bool check_down_rejected(Case& c,int rows,int sw) {
    K::native_expert_tq2_gpu_set_decode_counting(false);
    const bool refused=!K::native_expert_tq2_gpu_bench_launch_down_rows(rows,sw,c.nt,1,c.grp_ptr,c.grp_start,
        c.n_groups,c.ent_dst,c.hq,c.L,c.out,c.stream);
    const int budget=(sw==8?2:1)*rows*c.nt+34;
    std::printf("DOWN_PRUNED nt=%d R=%d SW=%d estimated_regs=%d refused=%d %s\n",
        c.nt,rows,sw,budget,(int)refused,refused?"PASS":"FAIL");
    return refused;
}
bool run_full(Case& c) {
    const size_t bytes=(size_t)c.nt*H*sizeof(float);
    std::vector<float> baseline((size_t)c.nt*H),optimized(baseline.size());
    Graph base,opt;
    set_env("STRATA_TQ2_GPU_GU_PAIR","0"); set_env("STRATA_TQ2_GPU_DOWN_ROWS","0");
    K::native_expert_tq2_gpu_set_decode_counting(false); K::native_expert_tq2_gpu_reset_stats();
    if(!poison(c,c.out,bytes)||!capture(c,0,base)||!launch(base,c)||!wait_stream(c)||
       !cuda_ok(cudaMemcpy(baseline.data(),c.out,bytes,cudaMemcpyDeviceToHost),"full baseline")) return false;
    const int sw=c.nt<=6?8:16;
    set_env("STRATA_TQ2_GPU_GU_PAIR","1"); set_env("STRATA_TQ2_GPU_DOWN_ROWS","2");
    set_env("STRATA_TQ2_GPU_DOWN_SUBWARP",sw==8?"8":"16");
    K::native_expert_tq2_gpu_set_decode_counting(true); K::native_expert_tq2_gpu_reset_stats();
    if(!poison(c,c.out,bytes)||!capture(c,0,opt)||!launch(opt,c)||!wait_stream(c)||
       !cuda_ok(cudaMemcpy(optimized.data(),c.out,bytes,cudaMemcpyDeviceToHost),"full optimized")) return false;
    const auto st=K::native_expert_tq2_gpu_stats();
    K::native_expert_tq2_gpu_set_decode_counting(false);
    const Err err=compare(baseline,optimized);
    const uint64_t gu_expected=(uint64_t)c.nt*2*640*20,down_expected=(uint64_t)H*5;
    const bool pass=err.max_abs==0&&err.relative_rms==0&&st.gu_pair_launches==1&&st.down_rows_launches==1&&
        st.gu_pair_fallback_launches==0&&st.down_rows_fallback_launches==0&&
        st.gu_pair_entries==(uint64_t)c.nt&&st.down_rows_entries==(uint64_t)c.nt&&
        st.gu_weight_decodes==gu_expected&&st.down_weight_decodes==down_expected;
    std::printf("FULL nt=%d R=2 SW=%d max_abs_diff=%.9g relative_rms=%.9g GU_decodes=%llu/%llu Down_decodes=%llu/%llu %s\n",
        c.nt,sw,err.max_abs,err.relative_rms,(unsigned long long)st.gu_weight_decodes,(unsigned long long)gu_expected,
        (unsigned long long)st.down_weight_decodes,(unsigned long long)down_expected,pass?"PASS":"FAIL");
    return pass;
}
bool run_offset_stride() {
    Case c;
    if(!make_case(8,c)||!wait_stream(c)) return false;
    if(!cuda_ok(cudaFree(c.grp_ptr),"free old pointers")) return false;
    c.grp_ptr=nullptr;
    if(!cuda_ok(cudaFree(c.grp_start),"free old starts")) return false;
    c.grp_start=nullptr;
    if(!alloc_device(&c.grp_ptr,2*sizeof(unsigned long long),"group pointers")||
       !alloc_device(&c.grp_start,3*sizeof(int32_t),"group starts")) return false;
    c.groups=2; c.grid_groups=1;
    const unsigned long long addr=reinterpret_cast<unsigned long long>(c.blob);
    const unsigned long long ptrs[2]={addr,addr};
    const int32_t starts[3]={1,4,8},groups=2;
    const int32_t toks[8]={0,7,6,5,4,3,2,1},dst[8]={0,7,6,5,4,3,2,1};
    if(!cuda_ok(cudaMemcpy(c.grp_ptr,ptrs,sizeof(ptrs),cudaMemcpyHostToDevice),"group pointers")||
       !cuda_ok(cudaMemcpy(c.grp_start,starts,sizeof(starts),cudaMemcpyHostToDevice),"group starts")||
       !cuda_ok(cudaMemcpy(c.n_groups,&groups,sizeof(groups),cudaMemcpyHostToDevice),"group count")||
       !cuda_ok(cudaMemcpy(c.ent_tok,toks,sizeof(toks),cudaMemcpyHostToDevice),"permuted tokens")||
       !cuda_ok(cudaMemcpy(c.ent_dst,dst,sizeof(dst),cudaMemcpyHostToDevice),"permuted output")) return false;
    const size_t bytes=(size_t)c.nt*H*sizeof(float);
    std::vector<float> a((size_t)c.nt*H),b(a.size()),va,vb;
    Graph base,opt;
    set_env("STRATA_TQ2_GPU_GU_PAIR","0"); set_env("STRATA_TQ2_GPU_DOWN_ROWS","0");
    K::native_expert_tq2_gpu_set_decode_counting(false);
    if(!poison(c,c.out,bytes)||!capture(c,0,base)||!launch(base,c)||!wait_stream(c)||
       !cuda_ok(cudaMemcpy(a.data(),c.out,bytes,cudaMemcpyDeviceToHost),"offset baseline")) return false;
    set_env("STRATA_TQ2_GPU_GU_PAIR","1"); set_env("STRATA_TQ2_GPU_DOWN_ROWS","2");
    set_env("STRATA_TQ2_GPU_DOWN_SUBWARP","32");
    K::native_expert_tq2_gpu_set_decode_counting(true); K::native_expert_tq2_gpu_reset_stats();
    if(!poison(c,c.out,bytes)||!capture(c,0,opt)||!launch(opt,c)||!wait_stream(c)||
       !cuda_ok(cudaMemcpy(b.data(),c.out,bytes,cudaMemcpyDeviceToHost),"offset optimized")) return false;
    const auto counted=K::native_expert_tq2_gpu_stats();
    K::native_expert_tq2_gpu_set_decode_counting(false);
    bool sentinel=true;
    for(int j=0;j<H;++j) {
        uint32_t x,y; std::memcpy(&x,&a[4*H+j],sizeof(x)); std::memcpy(&y,&b[4*H+j],sizeof(y));
        sentinel=sentinel&&x==0xffffffffu&&y==0xffffffffu;
    }
    for(int row=0;row<8;++row) if(row!=4) for(int j=0;j<H;++j) {
        va.push_back(a[(size_t)row*H+j]); vb.push_back(b[(size_t)row*H+j]);
    }
    const Err err=compare(va,vb);
    K::NativeExpertLayout bad=c.L; bad.n_embd=2559;
    const bool refused_h=!K::native_expert_tq2_gpu_bench_launch_down_rows(2,32,8,1,c.grp_ptr,c.grp_start,c.n_groups,c.ent_dst,c.hq,bad,c.out,c.stream);
    bad=c.L; bad.n_ff=639;
    const bool refused_f=!K::native_expert_tq2_gpu_bench_launch_down_rows(2,32,8,1,c.grp_ptr,c.grp_start,c.n_groups,c.ent_dst,c.hq,bad,c.out,c.stream);
    const bool counts=counted.gu_pair_entries==7&&counted.down_rows_entries==7&&
        counted.gu_weight_decodes==(uint64_t)7*2*640*20&&counted.down_weight_decodes==(uint64_t)2*H*5;
    const bool pass=sentinel&&refused_h&&refused_f&&counts&&err.max_abs==0&&err.relative_rms==0&&
        counted.gu_pair_launches==1&&counted.down_rows_launches==1&&
        counted.gu_pair_fallback_launches==0&&counted.down_rows_fallback_launches==0;
    std::printf("OFFSET_STRIDE max_abs_diff=%.9g relative_rms=%.9g sentinel=%d shape_refused=%d decode_1x=%d %s\n",
        err.max_abs,err.relative_rms,(int)sentinel,(int)(refused_h&&refused_f),(int)counts,pass?"PASS":"FAIL");
    return pass;
}
} // namespace

int main(int argc,char** argv) {
    const bool scan=argc>1&&std::strcmp(argv[1],"--scan")==0;
    const bool check=argc<=1||std::strcmp(argv[1],"--check")==0||scan;
    if(!check) { std::fprintf(stderr,"usage: tq2_ampere_bench [--check|--scan]\n"); return 2; }
    int dev=0,major=0,minor=0;
    if(cudaGetDevice(&dev)!=cudaSuccess||
       cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,dev)!=cudaSuccess||
       cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,dev)!=cudaSuccess) {
        std::fprintf(stderr,"SKIP: no CUDA device available\n"); (void)cudaGetLastError(); return 77;
    }
    if(major!=8||minor!=6) { std::fprintf(stderr,"SKIP: requires SM86; current device is SM%d%d\n",major,minor); return 77; }
    std::printf("TQ2_T CUDA Graph sweep: device=%d SM=%d.%d shape=%d/%d block=%zuB\n",dev,major,minor,H,F,sizeof(block_tq2_t));
    const int iters=scan?SCAN_ITERS:CHECK_ITERS;
    const int nts[]={1,2,3,4,6,8};
    bool ok=true;
    for(int nt:nts) {
        Case c; if(!make_case(nt,c)) return 1;
        ok=run_gu(c,iters)&&ok;
        ok=run_fused_gu(c,iters)&&ok;
        ok=run_full(c)&&ok;
        for(int rows:{2,4}) for(int sw:{8,16,32}) {
            if(down_shape_supported(rows,sw,nt)) ok=run_down(c,rows,sw,iters)&&ok;
            else ok=check_down_rejected(c,rows,sw)&&ok;
        }
    }
    ok=run_offset_stride()&&ok;
    std::printf("TQ2_T SM86 sweep %s\n",ok?"PASS":"FAIL");
    return ok?0:1;
}
