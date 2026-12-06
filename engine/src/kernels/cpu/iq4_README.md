# CPU-only Hadamard IQ4 prototype (PR3, draft)

No production dispatch or GPU/PCIe changes. The cache is an independent
Linux prototype, not yet connected to expert jobs. Do not set the environment
variable expecting production activation.

## Standalone checks, from engine/src/kernels/cpu

```sh
g++ -std=c++17 -O3 -Wall -Wextra -Werror vnni_iq4.cpp iq4_test.cpp -o /tmp/iq4_test
/tmp/iq4_test 256
g++ -std=c++17 -O3 -Wall -Wextra -Werror -pthread vnni_iq4.cpp iq4_cache.cpp iq4_cache_test.cpp -o /tmp/iq4_cache_test
/tmp/iq4_cache_test
g++ -std=c++17 -O3 -Wall -Wextra -Werror -c vnni_iq4.cpp -o /tmp/iq4.o
objdump -d -C -Mintel /tmp/iq4.o | less
```

Observed on AMD EPYC 9V74, GCC 14.2 and Clang 17: AVX2 exact against
scalar IQ4, M=1..8 and signed int8 extremes. AVX-VNNI unavailable on this CPU;
VEX instruction encoding was checked, execution was not. Gaussian relative
L2 0.094024; two independently decoded original TQK6/K7 fixtures
0.099635 and 0.102038. Cache lifecycle checks and ASan/UBSan passed.
The 256 MiB standalone benchmark is IQ4-only, not an original-TQ comparison.

## Native TQ comparison (candidate, not yet built or run)

The CMake test target iq4_native_bench links strata_kernels_cpu; it calls the
repository's tq_state_table_for, tq_states, tq_gu_rows and tq_rows directly.
Build a native CPU test configuration, then run iq4_native_bench 0 145
and iq4_native_bench 0 146 to verify; run iq4_native_bench 256 145 2 or
iq4_native_bench 256 146 2 to time the three projections on the same TQ
streams. Setup may take much longer than the timed arms. It is single-thread
and uses fixed prequantized Q8_0 inputs, not a full expert token latency.
The synthetic thresholds are provisional, not model-quality approval.

## Remaining merge blockers

- Full native build and actual native baseline execution; local checkout
  blocked by GitHub DNS.
- Stable per-model cache owner, CPU-only hit counting at actual job admission,
  VRAM retirement notifications, immutable leases across gate/up and down,
  activation sidecars once per layer/token (down once per expert/token).
- Respect existing engine ISA caps, test the native opt-out and invariant
  arithmetic policy, and validate model logits/perplexity before enabling.
- AVX-VNNI execution on real hardware, full engine tests and multithread DRAM
  benchmark. M=6 currently splits 4+2; IQ3 is a reserved format enum only.
- Cache admission is synchronous and can stall the caller; bounded metadata
  slots can fill, and it needs real workload admission/eviction evaluation.

66 bytes/128 weights including scale is 4.125 bpw. GPU stays at original
26/30 bytes. At 80 GB/s physical DRAM throughput the IQ4 representation's
original-TQ-equivalent ceiling is 31.5/36.4 GB/s respectively, not 80.
