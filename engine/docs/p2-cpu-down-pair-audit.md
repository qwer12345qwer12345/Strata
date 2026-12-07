# P2 CPU Down PAIR_V2 audit — draft, performance gate OPEN

Base: prod/looped-gyro-m-opt @ 07382b23468c5fe9aa2c899a63bce02ac9cde65c.
Independent branch feat/p2-cpu-down-pair. No Loop or Gate+Up algorithm changes.

## Implementation
Opt-in STRATA_TQ_AVXVNNI_PAIR_V2=1 (default off), only single-matrix TQ2_T AVX2 dispatch, behind existing AVX-VNNI runtime detection. Explicit VEX GNU/Clang x86_64 register colouring for NT=1,2,3,4,6. NT=5,7,8 and odd tails use WIDE; no repeated decode. Old PAIR and WIDE switches remain intact when V2 is off. V2 wins dispatch priority when enabled; GU is unaffected. The row pair is contiguous in output; row-specific scales are independent. The four group FMA chains retain block order; final reduction is ((A0+A1)+(A2+A3))*2^-13. Integer sums fit int32 (32*32768*128=134217728). Finite fp16 scales and valid Q8 are tested; nonfinite payload equivalence is not claimed.

## Actual machine-code audit (isolated exact candidate)
Candidate source 10135 bytes, FNV-1a 3029bd4b. Compilers GCC 14.2.0 and Clang 17.0.0, -O3 -Wall -Wextra -Werror -mavx2 -mfma -mf16c, both default and -fno-omit-frame-pointer. Layout-equivalent TqAct wrapper (alignas(64) q[5120], d[160]; offset d=10240) rather than a full production TU. All four builds succeeded without warnings. GNU objdump -d -w -M intel, machine-code VNNI bytes checked for VEX C4/C5, physical XMM/YMM aliases treated as one register, backward CFG liveness to fixed point including loop backedge.

| NT | instructions | LUT | activation vector loads | VPDPWSSD | VPMADDWD | FMA | VPHADDD | vector stack refs | peak live |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|1|417|64|8|8|8|1|0|0|7|
|2|482|64|16|16|16|2|0|0|11|
|3|547|64|24|24|24|3|0|0|13|
|4|612|64|32|32|32|4|0|0|15|
|6|765|64|48|48|48|6|0|0|16|

Identical hot-loop results for GCC default/frame and Clang default/frame. Zero VPERMD. All counts per 128-value two-row block. Fallback WIDE is not claimed to satisfy the new kernel's zero-hadd requirement.

## Production codebook and runtime evidence
Real codebook from base engine/third_party/ggml/ggml-common-tq.h, blob 6e00a97d95bf204c6506ad00457f6de2ee5368a6; 4096 fp16 values, 8192 bytes, little-endian FNV-1a d0445261. Production mapping creates 32768 x 4 int16 entries (262144 bytes). Independent scalar vs copied baseline WIDE, old PAIR and exact V2 candidate in isolated harness. Host AMD EPYC 9V74, lacks AVX-VNNI but has AVX512VL/VNNI. GCC and Clang compile with VEX then only VPDPWSSD encoding prefix is changed to EVEX to execute on this CPU; not native VEX or production binary validation.

GCC 14.2 log:
~~~
codebook=4096 halves; LUT=262144 bytes; EVEX-only surrogate
memcmp PASS cases=11776 failures=0
~~~
Clang 17 log:
~~~
codebook=4096 halves; LUT=262144 bytes; EVEX-only surrogate
memcmp PASS cases=11776 failures=0
~~~

NT=1..8, n=128/256/384/640/1024/2560/5120, rows=7/8/9 plus 2560/2561 at n=640, pad=0/3, offsets=0/1/31/63, random/edge finite inputs, partial/empty ranges, output sentinels. Zero failures in both compilers for all three comparisons against scalar. The committed native test uses actual production APIs and LUT and additionally checks dispatch and invalid n; it has NOT been executed here.

## Exact stride interleaved microbenchmark (surrogate, NOT 270K)
n=640, rows=2560, stride=170, pinned CPU 0, 18 repetitions per path, cyclic rotation, denominator 18*2560*5 single-row blocks. All three results byte-equal. Timings ns/block; ratios WIDE/path; >1 is faster.

|NT|GCC WIDE|PAIR|V2|WIDE/PAIR|WIDE/V2|Clang WIDE|PAIR|V2|WIDE/PAIR|WIDE/V2|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|1|20.324|19.834|17.481|1.025|1.163|22.946|23.345|17.928|0.983|1.280|
|2|22.089|22.288|19.479|0.991|1.134|28.109|27.674|20.915|1.016|1.344|
|3|19.940|27.019|19.335|0.738|1.031|26.706|23.773|19.592|1.123|1.363|
|4|21.585|28.743|23.085|0.751|0.935|31.504|27.426|29.446|1.149|1.070|
|5|27.778|27.167|26.200|1.023|1.060|39.291|42.549|40.353|0.923|0.974|
|6|31.452|35.650|32.741|0.882|0.961|38.919|35.933|31.987|1.083|1.217|
|7|36.598|35.804|35.732|1.022|1.024|46.895|47.509|47.848|0.987|0.980|
|8|42.748|41.857|42.879|1.021|0.997|59.804|58.674|56.077|1.019|1.066|

GCC NT4/6 regress 6.95%/4.10% in time, respectively. NT5/7/8 are identical WIDE fallback, differences are measurement variation. Old PAIR also falls back for NT1/2. No performance acceptance, no universal win claimed. Native benchmark executable uses 60 reps and all six permutations, unlike isolated surrogate.

## Cache geometry
170=2*64+42. For aligned base, 32-row phase cycle: 12 rows touch 3 lines, 20 touch 4. Adjacent pairs cover 340 bytes; 16-pair phase cycle: 12 touch 6 lines, 4 touch 7. Average 6.25 lines per pair vs 7.25 independently counted, one shared boundary line. Whole matrix 435200 B, 6800 distinct aligned cache lines, 1280 pairs. Corresponding addresses separated by 2 or 3 cache lines; actual physical cache misses depend on alignment/cache set mapping and reuse. 64 LUT reads x 8 B = 512 logical LUT bytes per pair (1.0x WIDE), 8*NT activation YMM loads vs 16*NT WIDE, saving 256*NT logical activation bytes. No hardware counter measurement.

## Production source cross-check
Actual base header TqAct and function signatures read from repository; new declaration/definition/caller agree. Original tq_rows_avx2 and GU algorithm unchanged. Original cmake AVX2 source flags -mavx2;-mfma;-mf16c and STRATA_AVXVNNI definition preserved. New native test target has -Wall -Wextra -Werror and four CTest env variants. Compared actual base, PR24 head deaf72315836f572131e63f5212c883e6c0bec56 and feature changes: shared files have disjoint base-coordinate edits:
- cpu.cmake: ours 550 insertion, PR24 541 insertion.
- tq_cpu.hpp: ours 91 insertion, PR24 96 insertion.
- tq_avx2.cpp: ours 49/220 insertions, PR24 56/254 insertions.
- tq_cpu.cpp: ours 276 insertion, PR24 299:301 replacement.
Actual git merge-tree not run. No claim of verified merge/build compatibility.

## Reproduce native gates
Configure the production project using its normal dependencies/options, separately for GCC 14.2 and Clang 17, with CMAKE_CXX_FLAGS="-Wall -Wextra -Werror". Build the new tq_down_pair_v2_test target and run ctest --test-dir <build> -R '^tq_down_' --output-on-failure on AVX-VNNI hardware. For benchmark use STRATA_TQ_AVXVNNI=1 taskset -c <pinned-core> <build>/.../tq_down_pair_v2_test --bench (separate P/E cores, repeated sessions). Disassemble actual production tq_avx2.cpp object as well as isolated instantiations. Full native build, native VEX memcmp, full production TU disassembly, actual merge-tree against PR24, and 270K performance remain OPEN. Sandbox clone unavailable (DNS). Raw isolated assembly and per-instruction CSVs are in the separately supplied audit archive; this report records their summaries.

**Do not promote from Draft or enable by default until native gates pass.**
