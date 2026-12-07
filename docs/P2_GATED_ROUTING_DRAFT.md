# P2 gated routing — reference-only draft / NOT ready for blind benchmarks

Base: prod/looped-gyro-m-opt @ 07382b23468c5fe9aa2c899a63bce02ac9cde65c.

## Status

This draft adds a deterministic C++20 host reference and CMake test registration. It intentionally does NOT wire either policy into CUDA, CPU dispatch, or environment parsing. Do not treat this as a runtime acceleration, a measured quality improvement, or a production bitwise-parity certification. No existing runtime source is changed and no CUDA synchronization API call is added. The sandbox has GCC 14.2.0 but no nvcc and cannot resolve github.com for a full checkout; the repository was accessed through GitHub's API. Full CMake configuration, production parity, CUDA tests, and actual telemetry remain open.

## Baseline interface audit (line numbers at the pinned SHA)

| File | Lines | Contract / required integration |
|---|---|---|
| engine/src/core/layer.cpp | 417–465 | router projection, generic or native selection, weights and ordered doorbell; runtime g.n_expert and k |
| engine/include/strata/kernels/route_prior.hpp | 9–13 | historical fixed-geometry interface |
| engine/src/kernels/cuda/route_prior.cu | 30–83 | resident logit bonus, all ranks movable, weights already unbiased |
| engine/src/kernels/cuda/native_router.cu | 265–327 | native_route_resident margin / rank range, no bounded candidate window |
| engine/src/core/verify.cpp | 2799–2843 | loop gate LoRA and all verify routing paths |
| engine/src/core/verify.cpp | 2851–2898 | prior and resident replacement, tail renorm, device plan and doorbell; standard doorbell_publish_res does not publish weights |
| engine/include/strata/core/expert_source.hpp | 745–753 | expert_pool_dispatch_multi receives ids and n_tok/k, not weights |
| engine/src/core/expert_source.cpp | 5693–5717 | old distinct-expert window tail skip, before PCIe assignment |
| engine/src/core/expert_source.cpp | 5775–5802, 5970–6017 | actual kind classification: 0 VRAM, 1 PCIe, 2 peer/helper, -1 CPU; Foresight can make a miss a hit, remote may claim later |
| engine/src/core/expert_source.cpp | 6051–6055, 6083–6133 | prefetch and job construction; -2 skipped row zeroed |
| engine/CMakeLists.txt | 409–411 | adjacent host-test registration |

## Math

Let p be the unbiased full softmax, S the mass of original top K, A the mass of removed IDs, B the mass of introduced IDs, and S'=S-A+B. All replacements are distinct, anchored IDs untouched, and candidates come from original ranks K+1 through K+W. Each pair has 0 <= z_c-z_r <= tau. Thus B<=A, B>=exp(-tau) A and each removed p_c<=exp(tau) p_(K). For r replacements,

- 0 <= S-S' <= r (exp(tau)-1) p_(K).
- A <= r exp(tau) p_(K).
- Extend sparse distributions q and q' to all E IDs. Shared IDs gain mass when S'<=S, removed IDs lose A/S and introduced IDs gain B/S'. Exact L1(q,q')=2A/S, not 2(A-B)/S. It is nonzero for equal-logit swaps.
- An additional explicit removed-mass budget alpha=A/S caps L1 by 2 alpha. Combined bound: 2 min(alpha, r exp(tau) p_(K)/S).
- KL(q||p)=log(1/S), KL(q'||p)=log(1/S'). Their difference is log(S/S') <= -log(1-(1-exp(-tau))*A/S). KL(q||q') and KL(q'||q) are infinite for a nonzero positive-mass swap. Do not claim a finite direct KL bound. Jensen-Shannon <= ln(2)*TV is a finite alternative.
- For miss-only pruning normalize the actual original sum to 1 before comparisons. If dropped mass is d, q'' is q' restricted to kept IDs and divided by 1-d. Exact L1(q',q'')=2d <= 2 min(1-M, D_max*w_cap). KL(q''||q')=-log(1-d); reverse KL is infinite for positive dropped mass.
- Composition: L1(q,q'') <= min(2, 2A/S+2d). For a non-unit original FFN weight sum T, preserve T; the corresponding unnormalized L1 bound scales by T. Float output rounding requires an explicit tolerance, not literal exact real-arithmetic equality.
- No router-distribution bound alone proves equal FFN output or zero quality loss: if expert outputs have norm <= L, output perturbation <= T*L*L1 for fixed expert outputs. Measure quality on target machine.

## Reference interface and proposed runtime configuration

The new header accepts runtime E/K through spans, stable descending IDs (ties by ID), per-layer residency snapshot and final per-slot CPU mask. It returns row-level counters; it allocates and sorts on host and is NOT a hot-path implementation. Prior swaps weakest eligible original cold with an in-window resident, re-sorts by raw score and renormalizes from unbiased logits to original total weight. Miss keeps fixed slots and zeroes dropped weights; an integrating caller must actually suppress CPU tasks and feed identical new weights to the FFN combine. Protected layer is currently a boolean input.

Proposed environment keys (NOT yet parsed): STRATA_PRIOR_GATED=0, STRATA_PRIOR_PROTECT_TOP=2, STRATA_PRIOR_CAND_WINDOW=0, STRATA_PRIOR_MAX_SWAPS=0, STRATA_PRIOR_MARGIN_MAX=0, STRATA_PRIOR_REMOVED_MASS_MAX=0, STRATA_MISS_TOPK=0, STRATA_MISS_TOPK_MIN_KEEP=0, STRATA_MISS_TOPK_MASS=1, STRATA_MISS_TOPK_MAX_W=0, STRATA_MISS_TOPK_MAX_DROP=0, STRATA_MISS_TOPK_PROTECT_LAYERS. Explicitly reject invalid parameters and conflict with legacy STRATA_ROUTE_PRIOR / STRATA_ROUTE_RESIDENT / STRATA_ROUTE_TAIL_SKIP (and associated renorm); do not silently stack quality-altering strategies.

Suggested starting sweeps after integration (clamp candidate width and rank limits to actual geometry; no change if protected minimum >= K):

| parameter | conservative | balanced | aggressive |
|---|---:|---:|---:|
| protect_top | 5 | 4 | 3 |
| candidate_window | 2 | 4 | 8 |
| max_swaps | 1 | 1 | 2 |
| margin_max | .025 | .05 | .10 |
| removed_mass_max | .01 | .025 | .05 |
| min_keep | 5 | 5 | 4 |
| mass | .99 | .975 | .95 |
| max_w | .01 | .015 | .025 |
| max_drop | 1 | 2 | 2 |

These are explicit experimental budgets, not validated thresholds. Protect first/last and sensitive physical layers / loop passes until target evidence supports relaxing. Sweep prior-only and miss-only before combined, with identical seeds, prompt, model, cache conditions and pi v1.8.0 tasks.

## Required runtime follow-up

1. GPU prior: generic dimension-aware warp selection before plan/doorbell, use the original rank interval and valid residency snapshot. Preserve existing path when disabled and preserve raw normalization. Test tie order, malformed scores, graph replay, noncanonical geometry, residency updates and legacy conflicts.
2. Miss: publish original per-row weights through the existing ordered doorbell only when enabled; use final CPU classification after PCIe/Foresight/remote decisions, before CPU prefetch/job construction. Carry a fixed-slot drop mask and normalized weights back via the existing ordered completion protocol, with a single source of truth for GPU combine. Audit all graph and device-plan variants, remote and peer paths; fail closed on unsupported paths. Do not add CUDA synchronization or hot-path locks.
3. Telemetry: aggregate swap count, actual margin/anchor/budget rejections, before/after resident rows, gap sum, CPU row count before prune, dropped rows, mass sum per token and maximum individual weight. Distinguish logical rows from deduplicated CPU expert jobs. Piggyback the existing request/window summary only; disabled path no counters, enabled overhead must be measured.
4. Full CMake/GPU compile and regression; production off/on bitwise parity, CUDA sync diff, exact routing/FFN checks, target A/B; no performance or quality claims until these pass.

## Sandbox test

Executed:
```sh
g++ -std=c++20 -Wall -Wextra -Werror -O2 -Iengine/include engine/tests/core/p2_route_policy_test.cpp -o /tmp/p2_route_policy_test
/tmp/p2_route_policy_test
```

GCC 14.2.0; exit 0.
```
PASS: disabled identity, guards, mass conservation, L1 bounds; 2000 deterministic randomized rows
```

Local git blob SHA equals remote blob SHA:
- header e38d42517f3675b830ba225531656b9ed6ecb3e9
- test e97e517d1b13b77c741052d4d61b941a68fcd830

Reference tests check disabled memcmp identity, protected IDs, high-margin rejection, mass budget, VRAM/non-CPU retention, protected layer, weight sum error <1e-6, analytic L1 and mass-loss bounds over deterministic random geometries. They do not exercise GPU, the production dispatch ABI, or the production bitwise baseline.
