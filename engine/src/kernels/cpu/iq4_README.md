# CPU Hadamard IQ4_G128 (PR3)

Experimental Linux x86-64 GNU/Clang native-expert backend. Opt-in:
`STRATA_CPU_VNNI_CACHE_MIB=8192 STRATA_CPU_VNNI_CACHE_MIN_HITS=3`.
Unset/zero budget creates no cache or activation sidecar. TQK6/TQK7
with Hadamard-folded gate/up and down, Q8_0 activations and whole 128-weight
blocks are eligible; other formats and unsupported ISA builds remain native.
AVX-VNNI is gated by CPUID/XCR0 and the engine's existing ISA caps.
`STRATA_TQ_ISA=avx2` forces IQ4 AVX2; `STRATA_NO_TQ_KERNELS=1` disables IQ4.

## Lifetime and numerics

The source generation owns the dense layer/expert cache. Close/reopen clears
it. Count CPU-only distinct expert evaluations. A miss computes original TQ;
admission synchronously repacks the valid original blob at the hit threshold.
The next CPU hit uses an immutable lease, bypassing that expert's CPU prefetch
and blob read. Fetch 2 promotion retires the entry; the host residency table
covers other promotions at each layer. Active leases stay charged and
readable until drained. Anonymous page-rounded mappings and reserved metadata
are budgeted, never CUDA-pinned. Sidecar scratch is separately allocated only
for eligible opt-in layers. This is a per-source cache budget, not total RSS.
Gate Q8_0 values, scales and four 32-value corrections per 128 weights are
shared by token across experts. Down sidecars belong to each expert's SwiGLU
output. Ordinary, NUMA and dependency-mode row ranges use the same lease for
both projections; no lazy mutation inside row workers.

IQ4 is lossy: admission/eviction can change representations across windows.
M-invariance within IQ4 does not imply original-TQ bit identity or identical
logits across cache histories. Leave off for original-TQ exact replay.
M=1/2/3/4 and M=6 have dedicated two-row kernels; M=5/7/8 use 4+tail.
IQ3 is a reserved enum only. GPU weights, VRAM slots and PCIe formats remain
unchanged.

## CPU verification

From engine/src/kernels/cpu (GCC 14.2):
```sh
g++ -std=c++17 -O3 -Wall -Wextra -Werror vnni_iq4.cpp iq4_test.cpp -o /tmp/iq4_test
/tmp/iq4_test
g++ -std=c++17 -O3 -Wall -Wextra -Werror -pthread vnni_iq4.cpp iq4_cache.cpp iq4_cache_test.cpp -o /tmp/iq4_cache_test
/tmp/iq4_cache_test
g++ -std=c++17 -O3 -Wall -Wextra -Werror -pthread vnni_iq4.cpp iq4_cache.cpp iq4_runtime_test.cpp -o /tmp/iq4_runtime_test
/tmp/iq4_runtime_test
g++ -std=c++17 -O3 -Wall -Wextra -Werror -c vnni_iq4.cpp -o /tmp/iq4.o
objdump -d -C -Mintel /tmp/iq4.o | less
```

From engine/:
```sh
cmake --preset cpu-check-native
cmake --build --preset cpu-check-native --target iq4_test iq4_cache_test iq4_runtime_test iq4_native_bench
ctest --test-dir build/cpu-check-native -R '^iq4_' --output-on-failure
build/cpu-check-native/iq4_native_bench 256 145 1
build/cpu-check-native/iq4_native_bench 256 146 1
```

Native benchmark calls original tq_gu_rows/tq_rows and original TQ state
table. Both working sets contain at least the requested native MiB; eight
synthetic seeds replicated to disjoint pages keep setup bounded. Raw is
physical packed weights+scales / elapsed seconds; Effective is M * Raw.
TQ-equivalent bytes/s is separate. Algorithmic bytes, not controller
counters. Gate/Up and three-projection speedups compare the same M original
AVX2 arm. Single thread, fixed prequantized hidden input: excludes routing,
rotation, hidden requantization, admission and GPU. Setup time is separate.
66 B/128w (4.125 bpw) gives 31.5/36.4 GB/s TQK6/7 equivalent ceilings at
80 GB/s physical bandwidth.

## Validation boundary

Standalone GCC 14.2 IQ4 parity M=1..8, cache lifecycle, concurrent row slices,
sidecar tests and ASan/UBSan passed. M=6 double-row VEX variant contains 48
vpdpbusd, 8 vpshufb and no vector stack accesses. Sandbox AMD EPYC 9V74 lacks
AVX-VNNI CPUID; VEX runtime not tested. Full native/CUDA engine and CMake
integration not built in sandbox. Verify native CPU preset and 270K/3080
before default or end-to-end claims. Synchronous admission may spike cold
latency; measure hit rates, memory pressure, NUMA locality and model quality.
