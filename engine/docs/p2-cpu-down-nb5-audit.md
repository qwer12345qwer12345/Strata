# P2 CPU Down NB5 specialisation — PR #25 follow-up

Previous head: 98b855b2bdbf88b9a1cc259285d57d137092ea3f. Base unchanged:
prod/looped-gyro-m-opt @ 07382b23468c5fe9aa2c899a63bce02ac9cde65c.
Keep Draft; the all-width performance gate is OPEN.

## Architecture / dispatch

Existing default-off STRATA_TQ_AVXVNNI_PAIR_V2=1 now selects DOWN_NB5 for
single-matrix TQ2_T AVX2+AVX-VNNI n=640 and stride=170 only. Other shapes,
including padded 640 rows, retain the previous generic PAIR_V2. The old
PAIR_V2 enum remains an explicit benchmark comparator; no new env variable.
Gate+Up unchanged.

NT=1/2: four adjacent rows per tile, each activation vector loaded once for
four weights. Four group-major independent FMA chains retain block order.
NT1 uses four row lanes; NT2 packs adjacent token lanes across four rows.
Four integer dot vectors are transposed using vertical unpack/add, with no
horizontal add. The output is already row-transposed: three vector adds in
the original ((A0+A1)+(A2+A3)) order, multiplication by 2^-13, then one
16-byte contiguous output store per token (NT2 needs lane deinterleave).
Remainder 2/3 rows uses prior PAIR_V2 plus WIDE single tail; 1 uses WIDE.

NT=3/4/6: five block bodies emitted at compile time, no inner counter/backedge.
Four PREFETCHT0 hints for compressed bytes 0/33/170/203 of the next row pair
occur before last-block FMA; branchless CMOV selects the current valid pair
at the tail. This is safe cross-row compressed-weight prefetch, NOT
predecoding or prefetching the indexed LUT. No extra LUT reads. It does
not establish that the L2 LUT latency is hidden. Remaining NT5/7/8 use WIDE.
All valid finite scales and Q8 data preserve arithmetic order; NaN payload
equivalence not claimed.

## Actual VEX machine-code audit

Candidate length 16716 bytes, FNV-1a 4b8cd1a7, Git blob
f9158ee52de7ff6472ba2eeb2e67d47078e69963, SHA-256
1707f41c0b9e9dc39c722cac259f50f64cadbbb8583cb8d37cfd28e1f59ed76f.
Actual header blob 44bee62405adefe26d29ca12c630e84b1b365e09.
Exact-header isolated instantiation using GCC 14.2.0 and Clang 17.0.0
-O3 -Wall -Wextra -Werror -mavx2 -mfma -mf16c, both default and
-fno-omit-frame-pointer. VNNI uses target("avxvnni") and explicit VEX;
no global AVX-VNNI switch in these four builds. GNU binutils 2.44.
All four builds succeeded. Re-read source/wrapper/header/script hashes
match the tested artifacts. Backwards CFG use/def liveness (physical
XMM/YMM aliases, both backedges), from zeroing to final output stores,
plus stack reference inspection of each complete instantiation.

|NT|Tile rows|LUT per 128-value tile block|activation YMM loads per block|LUT per 5-block tile|VNNI per tile|FMA per tile|hadd|vector stack|peak live|
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
|1|4|128|8|640|80|20|0|0|13|
|2|4|128|16|640|160|20|0|0|15|
|3|2|64|24|320|120|15|0|0|13|
|4|2|64|32|320|160|20|0|0|15|
|6|2|64|48|320|240|30|0|0|16|

Counts agree across all four builds. VPERMD=0, all VPDPWSSD have VEX
prefix C4/C5, no EVEX in the audited tile. LUT=32 per row per block,
1.0x WIDE. NT1/2 activation vector loads=25% of four separate WIDE rows.
Pair hints=4 per tile, quad hints=0. Peak union(live-in,live-out) same
as peak live above. The generic tails/fallbacks are not claimed to have
the new tiles' zero-hadd/zero-spill properties.

|NT|Static tile instructions (init to output)|GCC default bytes|GCC frame bytes|Clang default bytes|Clang frame bytes|
|--:|--:|--:|--:|--:|--:|
|1|804|3865|3873|3846|3844|
|2|905|4454|4445|4419|4418|
|3|2763|13629|13579|13450|13570|
|4|3098|15492|15417|15248|15408|
|6|3862|19852|19702|19448|19688|

Quad static body has one five-iteration block loop; pair static counts
include five copies and the output. Larger instruction footprint may
offset the eliminated counter/branch; no L1I/L2 performance counters
were measured.

## Native runtime and real codebook

The new host is Intel Xeon Platinum 8573C (KVM, avx_vnni present), not
the previous AMD EVEX-only surrogate, and not Core Ultra 7 270K.
The actual codebook header at 07382b234 was read again and independently
hashed: Git blob 6e00a97d95bf204c6506ad00457f6de2ee5368a6, 4096 FP16
values, FNV-1a d0445261. Runtime constructs 262144-byte LUT with
production state mapping. Isolated harness derived from the previous
PR25 audit uses scalar and WIDE copies, the exact old/new kernel sources,
and the corresponding valid-shape dispatch. Native compilation:
-O3 -Wall -Wextra -Werror -mavx2 -mfma -mf16c -mavxvnni.
No EVEX substitution. These are not linked full production CMake tests.

Actual GCC 14.2 and Clang 17 logs (each):
```
codebook=4096 halves; FNV1a=d0445261; LUT=262144 bytes; native VEX
memcmp PASS cases=30208 comparisons=90624 failures=0
```

NT1..8, n=128/256/384/640/1024/2560/5120; rows 1/2/3/4/5/7/8/9,
plus 2559/2560/2561 at n=640, padding 0/3, offsets 0/1/31/63,
random finite and finite edge scales/weights/activations, full/partial/
empty row ranges and sentinel comparisons. Three complete memcmp calls
against scalar per case. The committed production test now also covers
all of the above rows and the four direct modes plus public dispatch;
it was not linked/executed here.

## Native three-path benchmark (isolated, real geometry)

n=640, rows=2560, stride=170, CPU0 affinity. Five separate sessions per
compiler, 60 repetitions per path/session, all six permutations rotated.
Each session compares output to scalar before/after. Single-row-block
denominator = 60*2560*5. Median of five session means for each path;
ratios of medians, >1 is faster. ns/block:

|Compiler|NT|WIDE|old PAIR_V2|DOWN_NB5|WIDE/NB5|V2/NB5|
|---|--:|--:|--:|--:|--:|--:|
|GCC14.2|1|19.980|16.551|15.640|1.277|1.058|
|GCC14.2|2|25.438|22.134|19.881|1.280|1.113|
|GCC14.2|3|23.561|25.945|25.804|0.913|1.005|
|GCC14.2|4|27.696|31.275|31.010|0.893|1.009|
|GCC14.2|6|33.548|40.622|40.379|0.831|1.006|
|Clang17|1|29.544|17.393|16.533|1.787|1.052|
|Clang17|2|34.251|20.817|19.383|1.767|1.074|
|Clang17|3|36.229|25.836|26.768|1.353|0.965|
|Clang17|4|42.080|31.275|31.981|1.316|0.978|
|Clang17|6|46.332|40.500|40.857|1.134|0.991|

NT1/2 improve over both comparators on these median measurements.
NT3/4/6 are essentially unchanged versus V2 in GCC and regress slightly
versus V2 in Clang. GCC NT3/4/6 are slower than WIDE. These measurements
do NOT establish theoretical optimum or a universal speedup. Virtual
CPU frequency and scheduling noise remain. No 270K P/E-core measurement.

## Reproduction / gates

From engine directory (GCC14.2 / Clang17, GNU objdump):
```sh
for c in g++-14 clang++; do
  for f in default frame; do
    flag=; [ "$f" = frame ] && flag=-fno-omit-frame-pointer
    "$c" -std=c++17 -O3 -Wall -Wextra -Werror -mavx2 -mfma -mf16c $flag \
      -Iinclude -Isrc/kernels/cpu -c tools/audit_down_nb5.cpp -o "$c-$f.o"
    objdump -d -w -M intel "$c-$f.o" > "$c-$f.asm"
  done
done
python3 tools/audit_down_nb5.py g++-14-default.asm g++-14-frame.asm clang++-default.asm clang++-frame.asm
```

Production CTest target tq_down_pair_v2_test was updated; its existing
CTest registrations and flags are unchanged. Its --bench path compares
WIDE, prior PAIR_V2, DOWN_NB5 in-process. Full repository CMake build,
production TU machine-code audit, public-dispatch CTest, actual merge-tree
against PR24, and pinned 270K P/E-core performance remain open. Direct
GitHub clone failed DNS, so the native runtime evidence is from an isolated
harness, not a linked engine. Raw disassembly, object files, every-instruction
liveness CSVs, source hashes, codebook and all five-session logs are supplied
in the separate p2_down_nb5_native_audit.zip task artifact.

No promotion or production merge. Keep default off and Draft.
