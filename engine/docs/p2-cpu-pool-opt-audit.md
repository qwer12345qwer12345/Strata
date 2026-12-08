# P2 CPU pool red-team revision (Draft, do not merge)

Production base 07382b23468c5fe9aa2c899a63bce02ac9cde65c. All three switches default off and require explicit 1. No model format conversion. See PR #28 for exact source audit.

## Scope and correctness

- TQ native_fmt selects Q8_0, not Q8_1 (native_expert.cpp:365-376 at base). Q8_1 has 32 elements per block (act_ref.cpp:46-76); Q8_0 and Q8_1 block bytes are 34 and 36 (quant/types.hpp:39).
- Host prepares pointer identities only; workers claim disjoint 16-block (512-element) chunks. For n=2560 each token reads 2720 B and writes 5120 B int16 plus 320 B scale. Chunk writes occupy 16 int16 cache lines and one scale cache line; metadata counters are intentionally true-shared, token state is separated. Five chunks/token. Cache lifetime is the native pool batch (not across arbitrary batches); unsupported input sets fall back. A preempted producer may delay other consumers: not a wait-free latency guarantee. Down never consumes this cache. Original tq_gu_rows body and TqAct layout retained for PR24.
- Compact 64-row tile: 2048 B SwiGLU scratch at nt8. Q8_0/Q8_1 native quantizer receives whole 32-value blocks. Quant node is omitted in eligible Mode 10 epochs; final Gu acq_rel RMW joins all writes before Down publication. Hadamard Down, act dump, scale tails, unqualified formats fall back. Fusion-only TQ uses a task-local cache, never shares across experts unless the independent shared switch is on.
- Guided uses aligned 32-row Gu and 4-row Down bounds; 2x requested Gu and 3x requested Down counts capped by capacity and units. No topology-specific affinity assumption. Per-expert stack publication order means a late large task is still possible. No strict theoretical upper bound of one quantum, no microsecond prediction. In 6-expert case Gu is all 32-row units. Tail Down sizes for 6..10 experts: 8,8,12,12,16 rows (not always 4).
- No added std::mutex or cuda*Synchronize; prohibited inl paths untouched. Shared-source hunk isolation is not proof of an actual merge/build with PR24/25.

## Actual sandbox evidence

GCC 14.2.0, Linux AMD EPYC 9V74, 5 exposed CPUs. Clone failed: Could not resolve host: github.com. Independently copied DAG and test source matched Git blob hashes:
- ready_expert_dag.hpp 61580a24477d172770023bf007ce72645e9fd909
- cpu_relax.hpp c5dba7d3f52114aa7da51c58ffb521ade07348f9
- cpu_pool_sched_test.cpp c78d56d3194f13d0e5ba5fb7d5a76c1fa781aa34

Commands (include root contains strata/):
```sh
g++ -std=c++20 -O2 -Wall -Wextra -Werror -I. -pthread cpu_pool_sched_test.cpp -o sched
./sched
g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -fsanitize=thread -fno-omit-frame-pointer -I. -pthread cpu_pool_sched_test.cpp -o sched_tsan
TSAN_OPTIONS=halt_on_error=1 ./sched_tsan
```
Both exited 0. 24 threads, 200 epochs, 61000 exact tasks; non-atomic producer/consumer rows, complete Down outputs; no TSan report in that run.

Additional isolated copied cooperative unpack fragments (not full TU, not native Gu): ordinary strict build/run PASS, nt1..8/n2560, 24 threads, 160 epochs, 17280 token memcmp checks and 3600 exact chunks. TSan run timed out, not passed. Full CPU native CMake build and Q8_0/Q8_1 end-to-end memcmp tests remain unexecuted. No hardware speedup claim. Earlier unverified log in PR body superseded by this evidence.

## Deterministic discrete event simulation (actual test output)

512 seeds per experts/mode/fusion setting. 8 P speed 1.8–2.0, 11 E speed 1; per-expert cost multiplier 0.9–1.1, GU row cost 2, Down row cost 1, Quant 16, claim overhead 1. Simulates expert-major ready stack and immediate Down publication; abstract time units, not us. Claims are successful task pops; contention proxy = excess simultaneous contenders, NOT hardware CAS failures. Each pop also requires the existing remaining RMW and Gu completion requires its own RMW. Increased task count is material; no claim that added contention is negligible.

```
fused experts mode P50 P95 P99 claims/run contention_proxy/run
0 6 uniform 1043.42 1101.18 1111.42 126.0 30.63
0 6 guided 928.45 970.40 985.14 306.0 29.62
0 7 uniform 1148.99 1287.20 1345.94 133.0 28.28
0 7 guided 1106.07 1189.27 1223.79 322.0 27.81
0 8 uniform 1328.33 1481.28 1525.05 136.0 24.62
0 8 guided 1320.50 1387.94 1412.04 328.0 33.04
0 9 uniform 1561.42 1696.97 1725.00 135.0 25.91
0 9 guided 1456.85 1571.37 1605.01 324.0 30.21
0 10 uniform 1713.94 1933.75 2018.40 130.0 26.47
0 10 guided 1631.16 1740.92 1783.58 310.0 30.84
1 6 uniform 1046.87 1105.90 1148.32 120.0 23.71
1 6 guided 923.83 977.36 1007.00 300.0 24.91
1 7 uniform 1170.05 1272.33 1338.86 126.0 28.12
1 7 guided 1144.21 1206.75 1220.74 315.0 31.85
1 8 uniform 1348.03 1450.31 1516.02 128.0 26.73
1 8 guided 1281.04 1356.20 1380.49 320.0 28.57
1 9 uniform 1649.35 1745.62 1770.83 126.0 23.69
1 9 guided 1462.42 1546.42 1585.42 315.0 29.66
1 10 uniform 1711.88 1864.69 1952.86 120.0 25.95
1 10 guided 1656.86 1760.81 1799.77 300.0 31.21
PASS 24 threads / 200 epochs / 61000 exact tasks / real non-atomic producer-consumer rows
```

Remaining gates: complete native build, production memcmp all widths and flag combinations, full pool TSan, actual PR24/25 merge-tree and combined build, hardware 270K A/B with measured CAS retries/tail and logits. Draft only.
