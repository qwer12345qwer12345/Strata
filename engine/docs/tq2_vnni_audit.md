# TQ2_T AVX-VNNI experiment (draft, not a performance claim)

Base eddd15d8e924ede5d481a89e49e4123337b1aa3e. Route A is provisional: preserve 34 bytes/128 weights (2.125 bpw), no weight cache or pinned memory. The existing kernel uses signed-word VEX VPDPWSSD, NOT VPDPBUSD. State extraction is cheaper for KB=8, but the same 256 KiB LUT is used (32 x 8-byte lookups per block), already shared over tokens. Actual Intel P/E-core bottleneck remains unresolved.

## Local evidence and limitations

GCC Debian 14.2.0-19, AMD EPYC 9V74, no AVX-VNNI. Git clone failed due to DNS; compiled extracted rows_t, rows4, KB=8 state extraction, TqAct layout and paired candidate in an isolated translation unit, not the complete repo TU. Explicit noinline used to expose functions, so counts may differ from production. -O3 -mavx2 -mfma -mf16c -Wall -Wextra -Werror; objdump -d -Mintel -C. ASan/UBSan -O1 synthetic LUT/weights, 120 cases each fixed single and paired AVX2 vs generic AVX2, byte equality including untouched rows. No VNNI runtime or full CMake/link validation. Static counts: generic 32 VPDPWSSD / 0 VPDPBUSD / 0 YMM / 68 XMM direct stack references; fixed 1:4/0/0/0, 2:8/0/0/0, 3:12/0/0/0, 4:16/0/0/3, 6:24/0/0/11. Pair 3:6/0/3/0, 4:8/0/4/0, 6:12/0/6/0 (four group iterations, stack staging intentional). Stack counts include non-spill accesses. No measured performance advantage claimed.

## Static wiring

- native_expert.cpp: 677-678 gate/up -> tq_gu_rows; 803-804 down -> tq_rows; existing wiring unchanged.
- tq_cpu.cpp: 242-243 rows_on dispatch to tq_rows_avx2; 266-276 tq_rows; 279-310 tq_gu_rows uses rows_on twice; unchanged.
- tq_cpu.hpp: TqAct alignment 64, max tokens 8, tq_rows_avx2 signature unchanged.
- tq_avx2.cpp: existing compile/runtime VNNI and KB=8 checks dominate both new switches; exact string 1 enables; pair takes precedence; generic fallback unchanged.
- tq_avx2_pair.inl: four exact integer group sums per row, independent scales, original FMA block order and final parenthesization, fixed single odd tail.
- engine/CMakeLists.txt line 18 includes cmake/backends/cpu.cmake; existing per-file AVX2 flags and AVXVNNI detection unchanged; new x86 target in native tests section.
- No native ABI or cache lifecycle changes; no need to modify native_expert.cpp or root CMakeLists.txt just to repeat existing wiring.

## Target hardware verification

From repo root, using your normal engine CMake configuration (add your existing CUDA/ggml options as required):

```sh
cmake -S engine -B build-tq-audit -DCMAKE_BUILD_TYPE=Release -DSTRATA_BUILD_TESTS=ON -DSTRATA_NATIVE_EXPERTS=ON
cmake --build build-tq-audit --target tq_vnni_wide_test -j
ctest --test-dir build-tq-audit -R '^tq_vnni_' --output-on-failure
bin=$(find build-tq-audit -type f -name tq_vnni_wide_test -print -quit)
test -n "$bin"
export STRATA_TQ_AVXVNNI=1 STRATA_TQ_AVXVNNI_NARROW=0
export STRATA_TQ_AVXVNNI_WIDE=0 STRATA_TQ_AVXVNNI_PAIR=0
"$bin" --dump /tmp/tq-base.bin
STRATA_TQ_AVXVNNI_WIDE=1 "$bin" --dump /tmp/tq-wide.bin
STRATA_TQ_AVXVNNI_PAIR=1 "$bin" --dump /tmp/tq-pair.bin
cmp /tmp/tq-base.bin /tmp/tq-wide.bin
cmp /tmp/tq-base.bin /tmp/tq-pair.bin
"$bin" --bench
STRATA_TQ_AVXVNNI_WIDE=1 "$bin" --bench
STRATA_TQ_AVXVNNI_PAIR=1 "$bin" --bench
```

Run repeated interleaved A/B/C pinned to one P core and one E core separately, then production thread count and real experts. The row benchmark uses ~22 MB synthetic weights, not guaranteed beyond LLC; does not replace streaming or production tests. Do not enable by default or merge before actual VNNI parity, production integration build and performance acceptance. Test skip 77 is not a pass. 
