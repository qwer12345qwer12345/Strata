# PR #26 production integration audit

Pinned base: `07382b23468c5fe9aa2c899a63bce02ac9cde65c` (`prod/looped-gyro-m-opt`). Feature branch: `feat/p2-gated-prior-dynamic-topk`. This supersedes the reference-only status of the original draft. Production implementation exists; no CUDA toolchain or card is available in the sandbox, so this is a source audit, not a full-engine compilation/parity certificate.

## Baseline source contract (line numbers at pinned SHA)

| Source | Lines | Contract |
|---|---|---|
| engine/src/core/verify.cpp | 1572–1574, 2799–2843 | E from g.n_expert, K from ss.k. Looped gate LoRA: BF16 batched projection, loop_lora_add, then generic router_top10 unless 512 x 10 native condition holds. E=384 cannot hit native branch. Without gate LoRA, route_window_on chooses moe_route_window, otherwise moe_route per token. |
| engine/src/core/layer.cpp | 417–465, 514–530 | Generic router and per-token combine; no fixed model geometry in P2. |
| engine/src/kernels/cuda/router_top10.cu | 118–185 | Generic top-K from softmax scores; selected weight normalization. Prior fails closed on rounded-score ties whose ordering disagrees with raw logits. |
| engine/src/kernels/cuda/native_router.cu | 265–327 | Existing resident swap specializes geometry; not reused for E=384. |
| engine/src/kernels/cuda/route_prior.cu | 30–83 | Old logit bonus, unbiased weights, all ranks can move; unchanged when new features off. |
| engine/src/core/verify.cpp | 2851–2898, 2993–3011, 3026–3118, 3125–3148 | Router precedes doorbell/plan; grouped VRAM/PCIe jobs produce unweighted rows. Wait for CPU flag, copy rows, add GPU hits or fuse them into final weighted combine. Remote helper may pre-reduce weighted results; not supported by P2. |
| engine/src/kernels/cuda/native_moe.cu | 42–145, 191–235 | Scalar, vector, fused-hit combine all consume weight pointer at final sum; shared expert is separate. No signature change. |
| engine/src/core/expert_source.cpp | 5609–5611, 5669, 5775–5802, 5953–6017 | Multi-dispatch ABI; final kind -1 CPU, 0 VRAM, 1 PCIe, Foresight can turn miss into hit, 2 peer/helper. |
| engine/src/core/expert_source.cpp | 6041–6055, 6083–6164, 6185–6216 | Unweighted CPU rows, prefetch only -1, jobs grouped per expert and MAXT, actual njobs across landed batches. |
| engine/src/kernels/cuda/elementwise.cu | 238–260, 479–499, 522–536, 584–589 | Existing doorbell publishes x/ids/weights before system fence and seq increment; fused CPU wait and copy waits on flag in every block; same stream orders the following reload. Doorbell has 1024 route-entry capacity. |
| engine/src/kernels/cuda/verify_kernels.cu | 1397–1412 | Explicit wait_flag_ge and system visibility fence. |
| engine/src/core/verify.cpp | 573–585, 848–851, 1104–1105, 3219–3225, 4413–4472 | Existing mapped allocation/free, weight table, group ordering and CPU acquire/load fence then pool callback, host store fence and final flag. |
| engine/src/core/expert_source.cpp | 5831–5834, 5880–5884, 5939–5944 | Legacy admission can mutate host residency; P2 prior additionally requires certified final physical visit. |
| engine/src/program/generate.cpp | 15709–15779, 25694–25729 | Existing ordered residency patch and cache eviction protocol; reused rather than creating CUDA synchronization calls. |

For Gyro-M E=384 supplied by user, T=2 with gate LoRA is the generic router_top10 path, not native_router_top10_multi. Non-gate-LoRA layers follow route_window_on / per-token selection. Actual K comes from model metadata/session, not an assumed K=8 or K=10.

## Changed interfaces (current source; line anchors may shift with subsequent edits)

| File | Symbols and compatibility |
|---|---|
| engine/include/strata/core/p2_route_runtime.hpp | New PriorParams, PriorRow (host/device scalar aggregates), RuntimeMiss, RuntimeStats, RuntimeConfig; parse_runtime(Env), runtime_config(), cpu_job_count(ids,kind,n,MAXT), prune_cpu_row(float*,int32_t*,int,const RuntimeMiss&,bool,RuntimeStats&). Parser validates finite values, strict flags, positive enabled budgets, runtime E/K, layers and legacy conflicts. |
| engine/include/strata/kernels/route_prior.hpp | Includes runtime header. Existing route_prior_top10 unchanged. New route_gated_prior(const float*,const int32_t*,int32_t*,float*,int,int,int,core::p2::PriorParams,core::p2::PriorRow*,void*) and route_return_weights(float*,const float*,int,void*). |
| engine/src/kernels/cuda/route_prior.cu | gated_prior_k, p2_better, return_weights_k, two matching wrappers; CUDA-only guards exclude HIP/Metal. One warp/token, fixed 64 slots (generic router limit), no model-specific E/K and no dynamic allocation. Raw-logit order and cutoff validation; candidate window uses original rank; original anchor IDs retained; no swap means no mutation; prior statistics published before doorbell. |
| engine/include/strata/core/expert_source.hpp | Append host-only GpuPlanSink fields p2_weights, p2_stats, p2_protect, p2_prior_active; existing field order and existing PoolMultiFn/dispatch signatures unchanged. |
| engine/src/core/expert_source.cpp | expert_pool_dispatch_multi: after local final kind classification and before prefetch, use borrowed mapped weights to mark eligible CPU slots -3; count before grouping via MAXT; skip -3 before job construction, count actual njobs submitted. Existing -2 legacy behavior/counter kept. For prior, gate fetch admission on existing fetch_overwrite_safe lifecycle. |
| engine/include/strata/core/verify.hpp | p2_stats(), p2_reset_stats(), h_p2_prior_, m_p2_prior_, p2_stats_; no public pool signature change. |
| engine/src/core/verify.cpp | Verifier::init, destructor, record_window and serial run: optional mapped PriorRow storage allocated before capture/freed with existing host allocations; prior after baseline router, full doorbell when miss enabled, scoped host-only borrows, reload on same stream after existing CPU wait and before all combine variants. All-resident graphs bypass P2 (no cold experts). P2 disables host-bypass partial device-plan/hits modes. CUDA-only kernel calls guarded against HIP/Metal. |
| engine/src/program/generate.cpp | Startup parse, geometry/topology validation, startup summary, decode request reset and summary; both serve and CLI paths arm existing residency lifecycle when prior enabled. Prior rejects active background adaptation; final-visit gate prevents stale d_res in repeated physical layers. |
| engine/include/strata/core/p2_route_policy.hpp | Original independent host Oracle retained, not production hot path. |
| engine/tests/core/p2_route_policy_test.cpp | Original strict Oracle tests. |
| engine/tests/core/p2_route_runtime_test.cpp | Strict production helper differential, grouped job counting, scale identity, configuration and geometry rejection. |
| engine/tests/cuda/p2_route_graph_test.cpp | Actual generic router and gated CUDA graph capture/replay, varying residency, Oracle comparison, CPU helper and mapped weight return; CUDA-only CTest; not run in sandbox. |
| engine/CMakeLists.txt | Host tests C++20 and GCC strict warnings with assertions on. |
| engine/cmake/strata_gpu_engine.cmake | Existing CUDA route_prior.cu compilation retained; new CUDA graph parity test target uses strata_kernels and runtime target. |

## Runtime data ownership

1. GPU publishes prior statistics and baseline/post-prior ids, weights, activations via existing ordered doorbell; host observes sequence and load fence.
2. Host classifies final local GPU/PCIe/CPU jobs, publishes GPU plan and starts the existing transfer path. GPU work does not read w_ before combine.
3. Only kind==-1 entries may be pruned. kind=-3 bypasses CPU prefetch and job construction; row zeroed because fixed GPU layout is retained. Host returns normalized weights in h_w_ (existing mapped storage).
4. Existing host fences publish final CPU flag; GPU explicit wait or fused wait+copy completes before same-stream route_return_weights. Every final combine reads the same updated w_. Shared expert stays unscaled.
5. Host borrow lifetime is one synchronous pool callback; weight buffer cannot be reused by the next same-group doorbell until current graph combine has completed. No additional CPU/GPU blocking synchronization APIs or locks.

## Synchronization count audit

Literal call-pattern count on base and head, in order Stream / Device / EventSynchronize, including existing textual matches:

| File | Base | Head | Delta |
|---|---:|---:|---:|
| expert_source.cpp | 3 / 3 / 1 | 3 / 3 / 1 | 0 / 0 / 0 |
| verify.cpp | 28 / 1 / 2 | 28 / 1 / 2 | 0 / 0 / 0 |
| generate.cpp | 26 / 47 / 5 | 26 / 47 / 5 | 0 / 0 / 0 |
| route_prior.cu and all changed headers/test sources | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Total | 57 / 51 / 8 | 57 / 51 / 8 | 0 / 0 / 0 |

Existing residency eviction/patch path may run when feature enabled; no additional synchronization API call site. Enabled feature has extra kernels/mapped writes and counters; not a zero-overhead claim.

## Strict sandbox tests (executed)

GCC 14.2.0:
```sh
g++ -std=c++20 -Wall -Wextra -Werror -O2 -Iengine/include engine/tests/core/p2_route_runtime_test.cpp -o /tmp/p2_route_runtime_test
/tmp/p2_route_runtime_test
g++ -std=c++20 -Wall -Wextra -Werror -O2 -Iengine/include engine/tests/core/p2_route_policy_test.cpp -o /tmp/p2_route_policy_test
/tmp/p2_route_policy_test
```
```
PASS: runtime env/geometry rejection, final CPU kind filtering, scale identity, 4000 oracle rows
PASS: disabled identity, guards, mass conservation, L1 bounds; 2000 deterministic randomized rows
```
Local git blob hashes matched remote:
- runtime header 48bfc35311f14eb9ab7525b399e0a47deaabe128
- runtime test bbcbbe4c1c66f22d28bc7b9fc16ade4c3fbe49e0
- Oracle header e38d42517f3675b830ba225531656b9ed6ecb3e9
- Oracle test e97e517d1b13b77c741052d4d61b941a68fcd830

## Supported scope and outstanding validation

Solo CUDA serial Verify with CPU pool, spec >=2, runtime-valid E/K; no batch slots, pipelined windows, split/peer/helper GPU. Prior requires serial adaptation (disable adapt-async/overlap). Prior residency means the persistent device cache table, not a speculative Foresight claim. All-resident path is unchanged. Ordinary prefill and MTP drafter are not modified. Layer protection uses zero-based physical layer numbers, first,last aliases; all visits of a physical layer are protected. Both switches default off. Invalid/conflicting configuration is rejected, not silently clamped.

Per-request decode stats include prior entries/swaps, margin/anchor/budget blockers, resident entry counts, hit fractions and average gap; CPU rows before/drop count/fraction, mean dropped normalized mass per token-layer, largest dropped weight, grouped jobs before and actual submitted jobs. Logical pruned rows differ from grouped jobs. No telemetry is fabricated from the reference implementation.

The current sandbox has no nvcc or GPU and no full checkout. Full CMake build, CUDA graph test execution, end-to-end off/off bitwise parity, actual GPU/CPU handoff stress, numerical error/throughput on real model and pi v1.8.0 blind evaluation remain mandatory. The synthetic CUDA test is registered but unexecuted. Window-dependent CPU classification may change lossy routing between different speculative window shapes, so don't promise exact speculative equivalence or zero quality loss. These are validation gates, not an instruction to implement the missing main path.
