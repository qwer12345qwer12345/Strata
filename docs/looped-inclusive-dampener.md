# Looped Inclusive Host / Fetch Dampener — Draft verification notes

Base: `eddd15d8e924ede5d481a89e49e4123337b1aa3e` (engine 0.1.72 Looped). No old PR source files reused. Scope: single CUDA device, serial verifier and file-backed resident experts. New master flags default off. Inclusive needs enough actual available RAM and OS commit capacity after headroom and a fully pinned/mapped mirror; 64 GB installed RAM is not a guarantee. Unsupported configuration or failure to build the mirror explicitly falls back to Exclusive. Failure after an unpublished overwrite is fatal. Device-planned hits, multiple token groups and non-final physical-layer visits do not direct-promote under the new safety policy.

## Static symbol review (new source line numbers)
These are source inspections of the new blobs, not CUDA compilation or hardware tests.

| File | Lines | Check |
|---|---|---|
| `engine/include/strata/core/expert_source.hpp` | 436, 438, 700, 701, 702, 704, 828, 849 | Host-only metadata, declarations, immutable mirror state |
| `engine/src/core/expert_source.cpp` | 4067, 4666, 4832, 4835 | Complete mirror plan, full mapped pin gate, active marker |
| `engine/src/core/expert_source.cpp` | 3966, 4833, 4892, 4969, 4985, 5016, 5043, 5078, 5101, 5131, 5156, 5221, 5270, 5286 | Release, reserve/stage/commit/replace/RAM-install mutation guards |
| `engine/src/core/expert_source.cpp` | 5442, 5445, 5451, 5454 | Deferred commit and telemetry after existing fence |
| `engine/src/core/expert_source.cpp` | 5656, 5657, 5664, 5844, 5851, 5861 | Distinct-window evidence, hysteresis, protection and soft ranking |
| `engine/src/core/expert_source.cpp` | 5882, 5885, 5890, 5892, 5900, 5917, 5937, 5947 | Unsafe admission gate, budget, reservation and explicit D2H exclusion |
| `engine/src/core/verify.cpp` | 3080, 3081, 4074, 4076, 4078, 4321, 4427, 4494, 4526, 4695, 4752, 4986, 5852, 5917, 5967 | Existing copy kernels/fence, actual physical schedule and failure guard |
| `engine/src/program/generate.cpp` | 722, 12371, 12374, 12377, 12395, 15375, 15499, 15501, 15505, 15748, 25630, 25668, 25670, 25674, 25730 | Real loader, explicit fallback, profile/config and dispatch wiring |
| `engine/src/program/generate.cpp` | 15647, 15657, 15671, 15677, 15739, 15748, 23031, 23833, 25727, 25730, 25768, 25779, 25791, 25797, 26233 | Both driver paths retain NOWAIT and use prelaunch patch |
| `engine/src/program/generate.cpp` | 15828, 15830, 15851, 15934, 15954, 25844, 25846, 25867, 25916 | Ordinary adaptive refills share budget and protection |
| `engine/cmake/backends/cpu.cmake` | 24, 28, 32, 33 | CTest registrations and strict GCC flags |

Existing sync-call occurrence counts (base -> new, lexical count, not runtime profiling):
- engine/src/core/expert_source.cpp: cudaStreamSynchronize 3 -> 3; cudaDeviceSynchronize 3 -> 3; cudaEventSynchronize 1 -> 1
- engine/src/core/verify.cpp: cudaStreamSynchronize 28 -> 28; cudaDeviceSynchronize 1 -> 1; cudaEventSynchronize 2 -> 2
- engine/src/program/generate.cpp: cudaStreamSynchronize 25 -> 25; cudaDeviceSynchronize 47 -> 47; cudaEventSynchronize 5 -> 5

The direct copyback telemetry measures direct fetch attempts (not ordinary adaptive copies). In active Inclusive both direct and ordinary adaptive paths bypass the D2H exchange; immutable ownership guards cover the old memcpy paths. The prelaunch patch is required rather than silently falling back to a synchronizing full-table update. The existing graph completion and optional diagnostic fences remain; NOWAIT continues to query the event.

## Actual host-only test rerun
GCC (Debian 14.2.0-19) 14.2.0:
```bash
cd engine
for t in loop_slot_lifecycle inclusive_host fetch_window_diag fetch_dampener; do
  g++ -std=c++17 -Wall -Wextra -Werror -O2 -Iinclude tests/core/${t}_test.cpp -o /tmp/${t}_test || exit 1
  /tmp/${t}_test || exit 1
done
STRATA_DIAG_FETCH=1 /tmp/fetch_window_diag_test
```
Output:
```text
loop_slot_lifecycle_test: PASS
inclusive_host_test: PASS
fetch_window_diag_test: PASS
fetch_dampener_test: PASS
fetch_window_diag_test: PASS
```
All eight header/test Git blob IDs matched the files compiled locally. The sandbox has GCC but no nvcc and cannot clone github.com; the engine edits were applied to the exact remote source via Git objects. Full CUDA build, CMake configure, hardware parity, performance and real A/B not run. Do not merge until reviewed and verified on CUDA.

## A–E hardware validation
Run `bash tools/looped-inclusive-ab.sh ./your-benchmark.sh [args...]` from the repo root. The benchmark must start a fresh engine each time, use the same model, Looped adapter, expert profile, --resident-experts, --pcie-mode kernel, positive PCIe share, --adapt-every/--adapt-swaps, fixed input tokens, and one GPU with no batch/pipeline/spec split or --adapt-async. Ensure the real active logs agree with the requested arms; remove conflicting CLI flags. On Windows verify mapped pinning fits the device/OS limits.

| Arm | Inclusive | Dampener | Pin fraction |
|---|---:|---:|---:|
| A baseline | 0 | 0 | 0.25 |
| B pin ablation | 0 | 0 | 0 |
| C tight dampener | 0 | 1 | 0.25 |
| D isolate Inclusive | 1 | 0 | 0.25 |
| E Inclusive + tight dampener | 1 | 1 | 0.25 |

All arms retain STRATA_ADAPT_FETCH=2 and STRATA_ADAPT_NOWAIT=1. Enabled dampener defaults: 2 distinct windows, 8-window history, 4 swaps, 8388608 bytes, 2 copyback-batch syncs, 16-window protection, 8-window cooldown, anchor 2.0. When dampener is enabled the profile pin mask is soft rather than hard; unset fraction defaults to 0.25, explicit 0 remains opt-out. B intentionally removes the anchor mask for baseline ablation only.

Compare active mode, direct admissions/window, unsafe refusals (must be observable when otherwise eligible), copyback bytes/syncs (zero for D/E), exact token/logit parity and expert slot readback in a separate debug run, GPU trace with no direct D2H and no new window-level synchronization, hit rate, P50/P95/P99 Verify latency, and throughput. Report warm/cold separately. Debug readback/residency checks introduce their own synchronization; keep them out of performance arms. No hardware result claimed.
