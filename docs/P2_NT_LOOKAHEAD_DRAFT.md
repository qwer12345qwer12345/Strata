# P2 opt-in cold placement and lookahead (draft validation)

Base: 07382b23468c5fe9aa2c899a63bce02ac9cde65c, prod/looped-gyro-m-opt.

## Switches

All new switches are off unless explicitly nonzero.

- STRATA_PCIE_NT_ASYMMETRIC=1: choose the largest token multiplicities among pinned eligible cold experts, then finite historical heat, then existing routing order. The original PcieModel count and staging cap remain in force; the selected mask does not permute ids, weights, or output rows. Skip the asymmetric path for device-only hit planning, remote/peer/Foresight ownership, resident exchange and tail skip.
- STRATA_PCIE_NT_STATS=1: emit cumulative *actual* CPU and PCIe expert counts, mean nt and singleton fraction when asymmetric scheduling is active.
- STRATA_LOOKAHEAD_PREFETCH=1: four independent VRAM staging slots (4 * max_blob bytes), CUDA only, serial full-model T=2/G=1 mode 2, immutable Inclusive Host mirror. History of the last window's actual PCIe choices, indexed by execution step, predicts at most four experts for the next physical step. Use the existing independent copy stream, not the graph stream; event query is nonblocking. Exact ready key (window epoch, execution step, physical layer, expert, bytes) replaces only ptr2 source. Existing graph still makes the D2D copy to staging or Direct Promotion destination. A missing, late, full or quarantined slot uses the original mapped alias. Never mark a speculative copy copy_used_, never publish a speculative flag or map.
- STRATA_CPU_SPIN_PREFETCH=1: x86 native pool, same certified Inclusive Host history path; first still-cold CPU candidate supplies a stable mirror pointer. Each worker takes up to 64 T1 hints in a 4 KiB slice of its first 256 KiB, then up to 4096 hints for the 256 KiB regular trellis LUT. Once per published generation at park entry; check epoch, generation and stop before each hint. No modification to mode 10. LUT initialization is before thread startup. The immutable mirror must outlive the pool (generate declares source before pool). No promise of L2-exclusive fill or L1 nonpollution: PREFETCHT1 and NTA are cache hints, not placement guarantees.

No STRATA_PCIE_MIN_NT runtime knob: not required for fixed-m selection and a validated CPU overload predicate is not available.

## Baseline source ledger (line numbers are the original SHA)

- engine/include/strata/core/expert_source.hpp:403-440 GpuPlanSink counts/start/dst/tok/ptr/ptr2/start2/dst2, callbacks publish(void*), fetch(void*,const uint8_t* const*,int,size_t), host-only window metadata; 442-479 PcieModel; 535-656 ExpertDispatch; 849,901 inclusive_host_active and resident_blob.
- engine/src/core/expert_source.cpp:5609-5610 expert_pool_dispatch_multi signature; 5666-5692 distinct/first_of; 5734-5764 count and heat; 5789-5828 lane assignment and original row indices; 5880-5940 final visit gate and deferred update; 5953-5968 publish/fetch; 6132-6163 ExpertJobMulti.nt. 3966 immutable mirror until close; 4892 no exchange rotation for inclusive; 5316-5321 resident_blob; 5396-5415 pinned/device_alias.
- engine/include/strata/core/loop_slot_lifecycle.hpp:1-30 final physical visit gate; inclusive_host.hpp:25-54 reserve then commit.
- engine/src/core/verify.cpp:3537-3548 capture record_window; 2801-2828 true GPU router (including loop LoRA); 3055-3081 graph consumes host plan and mode-2 copy; 3125-3145 combine and 3202-3211 residual write; 4275 launch, 4313-4324 physical run_plan and serial gate, 4413-4435 host doorbell callback outside capture; 4526-4539 existing graph/copy fences and 4695 completion; 1278/1370-1371 baseline staging, 1397-1435 nonblocking streams, 4773-4811 ordered flag B and demand DMA, 4816-4829 existing copyback; 788-789/828 destructor fences.
- engine/include/strata/core/verify.hpp:831-842 copy_ and sink; 879 staging. engine/include/strata/kernels/verify_kernels.hpp:178-193 fetch_blobs/rebase_ptrs; engine/src/kernels/cuda/verify_kernels.cu:648-672 generic source load and target/rebase.
- engine/src/program/generate.cpp:8777 source and 9282 pool lifetime; 10768-10806 existing L3 mode-9 setup copies GPU BF16 router to host; 15285-15304 Foresight setup/detach; 15500-15503 and 25669-25672 inclusive flags; 15677-15678 and 25797-25798 completion commit. Existing lookahead submit (expert_source.cpp:3586-3605) and Foresight take (7441-7476) use existing mutexes; this feature does not call them.
- engine/include/strata/kernels/cpu/pool.hpp:263-272 L3Prefetch; 300-329 park/worker fields. engine/src/kernels/cpu/pool.cpp:827-833 constructor/SPIN_US; 1101-1164 park protocol; 1718-1840 existing mode-9 prefetch batch. engine/include/strata/kernels/cpu/tq_cpu.hpp:9-19,64-69 table contract; engine/src/kernels/cpu/tq_cpu.cpp:28-42,126-130 static table and first-use initialization; engine/cmake/backends/cpu.cmake:315-326 native link.

## Proof boundary

For fixed m and equal transfer bytes, if GPU time G(m) is independent of nt and CPU time is A + d*m + sum(c0 + c1*nt) with c1 > 0, exchange CPU b (nt_b > nt_a) with PCIe a. CPU time decreases by c1*(nt_b-nt_a) and GPU time stays constant, so max cannot increase; repeating exchanges proves top-m optimal. Strict max reduction requires CPU to be the bottleneck and improvement to cross no new bottleneck. If GPU time depends on nt, the proof no longer applies: CPU 4 -> 2 and GPU 3 -> 5 makes max 4 -> 5. PcieModel currently fits counts, not token-aware GPU costs. DDR contention, actual kernel times and launch overhead need paired hardware tests.

Predictions cannot choose route entries or output rows. Read-ready exact-key source substitution copies the same immutable bytes to the same target. Claimed slots retire only after a later actual doorbell or the next window after successful prior completion. Pending or stale slots require event completion to reclaim. Failed upload/record is quarantined. A concurrent reset is an atomic request observed by the single dispatcher, not a concurrent buffer free. No new CUDA synchronization call sites or hot-path mutexes. No graph capture changes. GPU/CPU lane arithmetic can differ at floating-point ties; do not equate exact per-layer route preservation with end-to-end bitwise or intelligence parity.

## Validation and remaining gates

Standalone C++20 tests compiled in a Linux sandbox with GNU 14.2.0 and CMake 3.31.6, -std=c++20 -Wall -Wextra -Werror:
```
cmake -S engine/tests/p2 -B /tmp/strata-p2-final
cmake --build /tmp/strata-p2-final -j2
ctest --test-dir /tmp/strata-p2-final --output-on-failure
```
2/2 passed. Local policy/test headers were matched by Git blob SHA; baseline loop_slot_lifecycle.hpp and inclusive_host.hpp also matched. Standalone testing does not compile the GPU/CPU runtime translation units. Repository clone from sandbox was blocked by DNS; connector allowed source inspection and commits. Full engine build, real CUDA Graph replay, model logits/token parity, hardware A/B and profiler traces are NOT run. Do not merge or enable by default until those pass. Particularly check mode-2 final physical visits, speculative source lifetime, copy engine contention, T1 cache effects, and default-off parity.
