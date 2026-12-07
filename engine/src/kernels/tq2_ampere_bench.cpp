// Independent TQ2_T SM86 CUDA Graph parity and shape sweep. Exit 77 without an SM86 GPU.
#include "strata/kernels/iq_kernels.hpp"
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
    int nt = 0;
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
                             1, c.nt, c.xq, c.scratch, c.out, c.stream, 1);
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


bool capture_down_bench(Case& c, int rows, int sw, const void* hq, Graph& g) {
    if (!cuda_ok(cudaStreamBeginCapture(c.stream, cudaStreamCaptureModeGlobal), "begin direct down capture")) return false;
    const bool launched = K::native_expert_tq2_gpu_bench_launch_down_rows(
        rows, sw, 1, c.grp_ptr, c.grp_start, c.n_groups, c.ent_dst, hq, c.L, c.out, c.stream);
    if (!launched) {
        (void) cudaStreamEndCapture(c.stream, &g.graph);
        return false;
    }
    if (!cuda_ok(cudaStreamEndCapture(c.stream, &g.graph), "end direct down capture")) return false;
    return cuda_ok(cudaGraphInstantiate(&g.exec, g.graph, nullptr, nullptr, 0), "direct down graph instantiate");
}
bool capture_down_dispatch(Case& c, const void* hq, Graph& g) {
    if (!cuda_ok(cudaStreamBeginCapture(c.stream, cudaStreamCaptureModeGlobal), "begin dispatch down capture")) return false;
    const bool launched = K::native_expert_tq2_gpu_bench_launch_down_dispatch(
        1, c.grp_ptr, c.grp_start, c.n_groups, c.ent_dst, hq, c.L, c.out, c.stream);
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
        const double d = (double) b[i] - (double) a[i];
        e.max_abs = std::max(e.max_abs, std::fabs(d)); d2 += d * d; a2 += (double) a[i] * a[i];
    }
    e.relative_rms = std::sqrt(d2 / std::max(a2, 1.0e-30));
    return e;
}
void print_attr(const char* n, const K::NativeExpertTq2GpuKernelAttributes& a) {
    std::printf("%s regs/thread=%d local/thread=%d shared/block=%d maxThreads=%d",
                n, a.registers_per_thread, a.local_bytes_per_thread, a.shared_bytes_per_block, a.max_threads_per_block);
}
bool run_gu(Case& c, int iters) {
    const size_t bytes = (size_t) c.nt * F * sizeof(float);
    std::vector<float> bg((size_t) c.nt * F), bu(bg.size()), og(bg.size()), ou(bg.size());
    Graph base, opt;
    set_env("STRATA_TQ2_GPU_GU_PAIR", "0"); set_env("STRATA_TQ2_GPU_DOWN_ROWS", "0");
    K::native_expert_tq2_gpu_reset_stats();
    if (!capture(c, 3, base) || !launch(base, c) || !wait_stream(c) ||
        !cuda_ok(cudaMemcpy(bg.data(), c.scratch, bytes, cudaMemcpyDeviceToHost), "copy baseline gate") ||
        !cuda_ok(cudaMemcpy(bu.data(), (uint8_t*) c.scratch + c.fa, bytes, cudaMemcpyDeviceToHost), "copy baseline up")) return false;
    float bt = 0; int be = 0;
    if (!time_graph(base, c, iters, bt, be)) return false;
    set_env("STRATA_TQ2_GPU_GU_PAIR", "1");
    K::native_expert_tq2_gpu_reset_stats();
    if (!capture(c, 3, opt) || !launch(opt, c) || !wait_stream(c) ||
        !cuda_ok(cudaMemcpy(og.data(), c.scratch, bytes, cudaMemcpyDeviceToHost), "copy paired gate") ||
        !cuda_ok(cudaMemcpy(ou.data(), (uint8_t*) c.scratch + c.fa, bytes, cudaMemcpyDeviceToHost), "copy paired up")) return false;
    float ot = 0; int oe = 0;
    if (!time_graph(opt, c, iters, ot, oe)) return false;
    const Err eg = compare(bg, og), eu = compare(bu, ou);
    const auto st = K::native_expert_tq2_gpu_stats();
    K::NativeExpertTq2GpuKernelAttributes ba{}, oa{};
    const bool attrs = K::native_expert_tq2_gpu_kernel_attributes(0, 1, 8, &ba) &&
                       K::native_expert_tq2_gpu_kernel_attributes(1, 1, 8, &oa);
    const double pair_entries_per_run = (double) st.gu_pair_entries / oe;
    const double fallback_entries_per_run = (double) st.gu_pair_fallback_entries / oe;
    const bool counts_ok = c.nt <= 6
        ? (std::fabs(pair_entries_per_run - c.nt) < 1e-9 && fallback_entries_per_run < 1e-9)
        : (pair_entries_per_run < 1e-9 && std::fabs(fallback_entries_per_run - c.nt) < 1e-9);
    const bool pass = attrs && st.gu_pair_launches == 1 && st.gu_pair_fallback_launches == 0 &&
                      counts_ok && eg.max_abs == 0.0 && eu.max_abs == 0.0 &&
                      eg.relative_rms == 0.0 && eu.relative_rms == 0.0;
    std::printf("GU nt=%d base=%.3fus paired=%.3fus speedup=%.3fx gate(abs=%.9g rms=%.9g) up(abs=%.9g rms=%.9g) launches=%llu blocks=%llu fallback_launches=%llu pair_entries/run=%.2f fallback_entries/run=%.2f ",
                c.nt, bt, ot, ot > 0 ? bt / ot : 0.0f, eg.max_abs, eg.relative_rms, eu.max_abs, eu.relative_rms,
                (unsigned long long) st.gu_pair_launches, (unsigned long long) st.gu_pair_blocks,
                (unsigned long long) st.gu_pair_fallback_launches,
                pair_entries_per_run, fallback_entries_per_run);
    if (attrs) { print_attr("base", ba); std::printf(" "); print_attr("paired", oa); }
    std::printf(" %s\n", pass ? "PASS" : "FAIL");
    return pass;
}
bool run_down(Case& c, int rows, int sw, int iters) {
    const size_t bytes = (size_t) c.nt * H * sizeof(float);
    const size_t hq_bytes = (size_t) c.nt * (F / 32) * sizeof(block_q8_1);
    std::vector<float> bo((size_t) c.nt * H), to(bo.size());
    Graph prep, base, tuned;
    set_env("STRATA_TQ2_GPU_GU_PAIR", "0");
    set_env("STRATA_TQ2_GPU_DOWN_ROWS", "0");
    set_env("STRATA_TQ2_GPU_DOWN_SUBWARP", "8");
    K::native_expert_tq2_gpu_reset_stats();

    // Phase 1 computes the exact q8_1 SwiGLU activation consumed by Down.
    if (!capture(c, 1, prep) || !launch(prep, c)) return false;
    const void* hq = (const uint8_t*) c.scratch + 3 * c.fa;

    // Benchmark the audited baseline Down kernel alone, not GU+SwiGLU+Down.
    if (!capture_down_baseline(c, hq, base) || !launch(base, c) || !wait_stream(c) ||
        !cuda_ok(cudaMemcpy(bo.data(), c.out, bytes, cudaMemcpyDeviceToHost), "copy baseline down")) return false;
    float bt = 0; int be = 0;
    if (!time_graph(base, c, iters, bt, be)) return false;

    char rb[8], sb[8];
    std::snprintf(rb, sizeof(rb), "%d", rows);
    std::snprintf(sb, sizeof(sb), "%d", sw);
    set_env("STRATA_TQ2_GPU_DOWN_ROWS", rows == 1 ? "0" : rb);
    set_env("STRATA_TQ2_GPU_DOWN_SUBWARP", sb);
    K::native_expert_tq2_gpu_reset_stats();
    const bool tuned_captured = rows == 1 ? capture_down_bench(c, rows, sw, hq, tuned)
                                         : capture_down_dispatch(c, hq, tuned);
    if (!tuned_captured || !launch(tuned, c) || !wait_stream(c) ||
        !cuda_ok(cudaMemcpy(to.data(), c.out, bytes, cudaMemcpyDeviceToHost), "copy tuned down")) return false;
    float tt = 0; int te = 0;
    if (!time_graph(tuned, c, iters, tt, te)) return false;
    const Err e = compare(bo, to);
    K::NativeExpertTq2GpuStats st = K::native_expert_tq2_gpu_stats();
    K::NativeExpertTq2GpuKernelAttributes ab{}, at{};
    const bool attrs = K::native_expert_tq2_gpu_kernel_attributes(2, 1, 8, &ab) &&
                       K::native_expert_tq2_gpu_kernel_attributes(3, rows, sw, &at);
    print_attr("baseline-down", ab); std::printf(" ");
    print_attr("tuned-down", at); std::printf(" ");
    const double entries_per_run = (double) st.down_rows_entries / te;
    const bool counts_ok = std::fabs(entries_per_run - c.nt) < 1e-9;
    const bool pass = attrs && st.down_rows_launches == 1 && st.down_rows_fallback_launches == 0 &&
                      counts_ok && e.max_abs == 0.0 && e.relative_rms == 0.0;
    std::printf("DOWN nt=%d R=%d SW=%d base=%.3fus tuned=%.3fus speedup=%.3fx abs=%.9g rms=%.9g launches=%llu blocks=%llu fallback_launches=%llu entries/run=%.2f ",
                c.nt, rows, sw, bt, tt, tt > 0 ? bt / tt : 0.0f, e.max_abs, e.relative_rms,
                (unsigned long long) st.down_rows_launches, (unsigned long long) st.down_rows_blocks,
                (unsigned long long) st.down_rows_fallback_launches, entries_per_run);
    std::printf("%s\n", pass ? "PASS" : "FAIL");
    return pass;
} Independent TQ2_T SM86 CUDA Graph parity and shape sweep. Exit 77 without an SM86 GPU.
#include "strata/kernels/iq_kernels.hpp"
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
    int nt = 0;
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
                             1, c.nt, c.xq, c.scratch, c.out, c.stream, 1);
    if (!cuda_ok(cudaStreamEndCapture(c.stream, &g.graph), "end capture")) return false;
    return cuda_ok(cudaGraphInstantiate(&g.exec, g.graph, nullptr, nullptr, 0), "graph instantiate");
}
bool launch(const Graph& g, Case& c) { return cuda_ok(cudaGraphLaunch(g.exec, c.stream), "graph launch"); }

bool capture_down_bench(Case& c, int rows, int sw, const void* hq, Graph& g) {
    if (!cuda_ok(cudaStreamBeginCapture(c.stream, cudaStreamCaptureModeGlobal), "begin direct down capture")) return false;
    const bool launched = K::native_expert_tq2_gpu_bench_launch_down_rows(
        rows, sw, 1, c.grp_ptr, c.grp_start, c.n_groups, c.ent_dst, hq, c.L, c.out, c.stream);
    if (!launched) {
        (void) cudaStreamEndCapture(c.stream, &g.graph);
        return false;
    }
    if (!cuda_ok(cudaStreamEndCapture(c.stream, &g.graph), "end direct down capture")) return false;
    return cuda_ok(cudaGraphInstantiate(&g.exec, g.graph, nullptr, nullptr, 0), "direct down graph instantiate");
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
    if (!cuda_ok(cudaEventCreate(&start), "create start event") ||
        !cuda_ok(cudaEventCreate(&stop), "create stop event")) return false;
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
        const double d = (double) b[i] - (double) a[i];
        e.max_abs = std::max(e.max_abs, std::fabs(d)); d2 += d * d; a2 += (double) a[i] * a[i];
    }
    e.relative_rms = std::sqrt(d2 / std::max(a2, 1.0e-30));
    return e;
}
void print_attr(const char* n, const K::NativeExpertTq2GpuKernelAttributes& a) {
    std::printf("%s regs/thread=%d local/thread=%d shared/block=%d maxThreads=%d",
                n, a.registers_per_thread, a.local_bytes_per_thread, a.shared_bytes_per_block, a.max_threads_per_block);
}
bool run_gu(Case& c, int iters) {
    const size_t bytes = (size_t) c.nt * F * sizeof(float);
    std::vector<float> bg((size_t) c.nt * F), bu(bg.size()), og(bg.size()), ou(bg.size());
    Graph base, opt;
    set_env("STRATA_TQ2_GPU_GU_PAIR", "0"); set_env("STRATA_TQ2_GPU_DOWN_ROWS", "0");
    K::native_expert_tq2_gpu_reset_stats();
    if (!capture(c, 3, base) || !launch(base, c) ||
        !cuda_ok(cudaMemcpy(bg.data(), c.scratch, bytes, cudaMemcpyDeviceToHost), "copy baseline gate") ||
        !cuda_ok(cudaMemcpy(bu.data(), (uint8_t*) c.scratch + c.fa, bytes, cudaMemcpyDeviceToHost), "copy baseline up")) return false;
    float bt = 0; int be = 0;
    if (!time_graph(base, c, iters, bt, be)) return false;
    set_env("STRATA_TQ2_GPU_GU_PAIR", "1");
    K::native_expert_tq2_gpu_reset_stats();
    if (!capture(c, 3, opt) || !launch(opt, c) ||
        !cuda_ok(cudaMemcpy(og.data(), c.scratch, bytes, cudaMemcpyDeviceToHost), "copy paired gate") ||
        !cuda_ok(cudaMemcpy(ou.data(), (uint8_t*) c.scratch + c.fa, bytes, cudaMemcpyDeviceToHost), "copy paired up")) return false;
    float ot = 0; int oe = 0;
    if (!time_graph(opt, c, iters, ot, oe)) return false;
    const Err eg = compare(bg, og), eu = compare(bu, ou);
    const auto st = K::native_expert_tq2_gpu_stats();
    K::NativeExpertTq2GpuKernelAttributes ba{}, oa{};
    const bool attrs = K::native_expert_tq2_gpu_kernel_attributes(0, 1, 8, &ba) &&
                       K::native_expert_tq2_gpu_kernel_attributes(1, 1, 8, &oa);
    const double pair_entries_per_run = (double) st.gu_pair_entries / oe;
    const double fallback_entries_per_run = (double) st.gu_pair_fallback_entries / oe;
    const bool counts_ok = c.nt <= 6
        ? (std::fabs(pair_entries_per_run - c.nt) < 1e-9 && fallback_entries_per_run < 1e-9)
        : (pair_entries_per_run < 1e-9 && std::fabs(fallback_entries_per_run - c.nt) < 1e-9);
    const bool pass = attrs && st.gu_pair_launches == 1 && st.gu_pair_fallback_launches == 0 &&
                      counts_ok && eg.max_abs == 0.0 && eu.max_abs == 0.0 &&
                      eg.relative_rms == 0.0 && eu.relative_rms == 0.0;
    std::printf("GU nt=%d base=%.3fus paired=%.3fus speedup=%.3fx gate(abs=%.9g rms=%.9g) up(abs=%.9g rms=%.9g) launches=%llu blocks=%llu fallback_launches=%llu pair_entries/run=%.2f fallback_entries/run=%.2f ",
                c.nt, bt, ot, ot > 0 ? bt / ot : 0.0f, eg.max_abs, eg.relative_rms, eu.max_abs, eu.relative_rms,
                (unsigned long long) st.gu_pair_launches, (unsigned long long) st.gu_pair_blocks,
                (unsigned long long) st.gu_pair_fallback_launches,
                pair_entries_per_run, fallback_entries_per_run);
    if (attrs) { print_attr("base", ba); std::printf(" "); print_attr("paired", oa); }
    std::printf(" %s\n", pass ? "PASS" : "FAIL");
    return pass;
}
bool run_down(Case& c, int rows, int sw, int iters) {
    const size_t bytes = (size_t) c.nt * H * sizeof(float);
    const size_t hq_bytes = (size_t) c.nt * (F / 32) * sizeof(block_q8_1);
    std::vector<float> base((size_t) c.nt * H), tuned(base.size());
    Graph bg, tg;
    set_env("STRATA_TQ2_GPU_GU_PAIR", "0"); set_env("STRATA_TQ2_GPU_DOWN_ROWS", "0");
    set_env("STRATA_TQ2_GPU_DOWN_SUBWARP", "8");
    if (!cuda_ok(cudaMemcpyAsync((uint8_t*) c.scratch + 3 * c.fa, c.hq, hq_bytes, cudaMemcpyDeviceToDevice, c.stream), "restore baseline hq")) return false;
    K::native_expert_tq2_gpu_reset_stats();
    if (!capture(c, 2, bg) || !launch(bg, c) ||
        !cuda_ok(cudaMemcpy(base.data(), c.out, bytes, cudaMemcpyDeviceToHost), "copy baseline down")) return false;
    float bt = 0; int be = 0;
    if (!time_graph(bg, c, iters, bt, be)) return false;
    char rb[8], sb[8]; std::snprintf(rb, sizeof(rb), "%d", rows); std::snprintf(sb, sizeof(sb), "%d", sw);
    set_env("STRATA_TQ2_GPU_DOWN_ROWS", rows == 1 ? "0" : rb);
    set_env("STRATA_TQ2_GPU_DOWN_SUBWARP", sb);
    if (!cuda_ok(cudaMemcpyAsync((uint8_t*) c.scratch + 3 * c.fa, c.hq, hq_bytes, cudaMemcpyDeviceToDevice, c.stream), "restore tuned hq")) return false;
    K::native_expert_tq2_gpu_reset_stats();
    const bool captured = rows == 1 ? capture_down_bench(c, rows, sw, tg) : capture(c, 2, tg);
    if (!captured || !launch(tg, c) ||
        !cuda_ok(cudaMemcpy(tuned.data(), c.out, bytes, cudaMemcpyDeviceToHost), "copy tuned down")) return false;
    float tt = 0; int te = 0;
    if (!time_graph(tg, c, iters, tt, te)) return false;
    const Err e = compare(base, tuned);
    const auto st = K::native_expert_tq2_gpu_stats();
    K::NativeExpertTq2GpuKernelAttributes ba{}, ta{};
    const bool attrs = K::native_expert_tq2_gpu_kernel_attributes(2, 1, 8, &ba) &&
                       K::native_expert_tq2_gpu_kernel_attributes(3, rows, sw, &ta);
    const double entries_per_run = (double) st.down_rows_entries / te;
    const bool counts_ok = std::fabs(entries_per_run - c.nt) < 1e-9;
    const bool pass = attrs && st.down_rows_launches == 1 && st.down_rows_fallback_launches == 0 &&
                      counts_ok && e.max_abs == 0.0 && e.relative_rms == 0.0;
    std::printf("DOWN nt=%d R=%d SW=%d base=%.3fus tuned=%.3fus speedup=%.3fx abs=%.9g rms=%.9g launches=%llu blocks=%llu fallback_launches=%llu entries/run=%.2f ",
                c.nt, rows, sw, bt, tt, tt > 0 ? bt / tt : 0.0f, e.max_abs, e.relative_rms,
                (unsigned long long) st.down_rows_launches, (unsigned long long) st.down_rows_blocks,
                (unsigned long long) st.down_rows_fallback_launches, entries_per_run);
    if (attrs) { print_attr("base", ba); std::printf(" "); print_attr("tuned", ta); }
    std::printf(" %s\n", pass ? "PASS" : "FAIL");
    return pass;
}
} // namespace

int main(int argc, char** argv) {
    const bool scan = argc > 1 && std::strcmp(argv[1], "--scan") == 0;
    const bool check = argc <= 1 || std::strcmp(argv[1], "--check") == 0 || scan;
    if (!check) { std::fprintf(stderr, "usage: tq2_ampere_bench [--check|--scan]\n"); return 2; }
    int dev = 0, major = 0, minor = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        std::fprintf(stderr, "SKIP: no CUDA device available\n"); (void) cudaGetLastError(); return 77;
    }
    if (major != 8 || minor != 6) {
        std::fprintf(stderr, "SKIP: requires SM86; current device is SM%d%d\n", major, minor); return 77;
    }
    std::printf("TQ2_T CUDA Graph sweep: device=%d SM=%d.%d shape=%d/%d block=%zuB\n",
                dev, major, minor, H, F, sizeof(block_tq2_t));
    const int iters = scan ? SCAN_ITERS : CHECK_ITERS;
    const int nts[] = {1, 2, 3, 4, 6, 8};
    bool ok = true;
    for (int nt : nts) {
        Case c;
        if (!make_case(nt, c)) return 1;
        ok = run_gu(c, iters) && ok;
        for (int rows : {1, 2, 4}) for (int sw : {8, 16, 32}) ok = run_down(c, rows, sw, iters) && ok;
    }
    std::printf("TQ2_T SM86 sweep %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
