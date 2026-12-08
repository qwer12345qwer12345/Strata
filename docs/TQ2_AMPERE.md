# Gyro-M TQ2_T SM86: strict one-pass GU and Down

Base audit: 07382b23468c5fe9aa2c899a63bce02ac9cde65c.
Branch: feat/p2-gpu-tq2-ampere. Draft PR #29.

This revision removes every entry-pair/chunk loop that decodes a GU or Down
weight row more than once. The 1.00x claim is asserted by benchmark counters
incremented at the actual Split<144>::load sites. Counting instantiations
are benchmark-only; production uses COUNT=false.

## Hard invariants

- Weight decode amplification is exactly 1.00x for every enabled NT, for
  both GU matrices and for Down. No 2+2, 2+2+2, or other weight-redecode
  tiling remains.
- All new global kernels use __launch_bounds__(256,4).
- Every optimized production launch checks actual function attributes:
  numRegs <= 64 && localSizeBytes == 0. A failed check selects the existing
  baseline kernel. The CUDA Graph test fails if the requested optimized
  kernel falls back.
- Baseline FP32 reduction trees are preserved. No single-accumulator
  reassociation is used.
- The Down CTA stages all activations for its entire NT capacity once in
  shared memory, then reuses each decoded weight row across every entry.
- No new explicit cuda*Synchronize call is introduced.

## Baseline accumulator audit: why GU has four partial sums

The production baseline row_dot_160_sub8 in iq_kernels.cu uses
float p[4][NC]: four independent FP32 partial sums for each matrix and
entry. The loops visit the 20 TQ2_T block/lane terms in baseline order,
then combine (p0+p2)+(p1+p3) before the 8-lane XOR reduction (4,2,1).
This is the same tree as the baseline 32-lane row sum.

Therefore:
- one matrix / one entry = 4 FP32 partial accumulators per lane;
- paired Gate+Up / one entry = 8;
- paired Gate+Up / two entries = 16.

Compressing this to one or two accumulators changes FP32 association and
cannot be advertised as bit-exact. The sequential kernel keeps four partial streams per entry for Gate,
then reuses those same arrays for Up. Each matrix weight is decoded once
and the exact per-matrix tree is retained.

## GU: paired short groups, one-pass sequential wide groups

A CTA owns 32 output columns (32 8-lane subwarps). For NT=1/2 it uses the
paired Gate/Up helper: one weight decode per matrix, one Q8_1 fragment
shared by both applications, register SwiGLU, shared transpose, then the
existing q8_1_store. For NT>=3 it completes all Gate rows first, stores
gate[entry][column] in shared memory, then completes all Up rows using the
same four partial accumulators. It applies SwiGLU in the register result
and overwrites the 1KiB shared tile before Q8_1 output. There is no FP32
Gate/Up/hidden global round trip.

The capacity template can also serve groups smaller than the batch
capacity: actual group NT<=2 takes the paired branch; actual NT>=3 takes
the sequential branch. The sequential branch holds four partial sums per
entry and reuses them between Gate and Up. Its source live budget is
4*NT+31 words; the mixed capacity kernel also contains the paired short-
group branch, so its maximum is 60 words for NT=3/4/6 and 63 for NT=8.

| NT | Executed path for an NT-sized group | GU weight decode amplification | Sequential live / kernel max budget (32-bit regs/thread) | Static SMEM |
|---:|---|---:|---:|---:|
| 1 | Paired Gate+Up | **1.00x** | 50 / 50 | 4,224 B |
| 2 | Paired Gate+Up | **1.00x** | 60 / 60 | 4,352 B |
| 3 | One-pass sequential Gate → Up | **1.00x** | 43 / 60 | 4,480 B |
| 4 | One-pass sequential Gate → Up | **1.00x** | 47 / 60 | 4,608 B |
| 6 | One-pass sequential Gate → Up | **1.00x** | 55 / 60 | 4,864 B |
| 8 | One-pass sequential Gate → Up | **1.00x** | 63 / 63 | 5,120 B |

The budget is an explicit source live-value allocation, not a compiler
register report. Runtime function attributes remain the hard gate.

GU counter assertion per expert group:
2 matrices * 640 rows * 20 TQ2_T blocks weight loads, independent of nt.
The test increments this counter only on lane t=0 at each actual
Split<144>::load invocation. It asserts equality, not a host-side estimate:
25,600 loads per expert group for every nt=1,2,3,4,6,8. NT affects the
number of activation applications, not the number of weight decodes.
Raw-GU diagnostics use the same one-pass schedule but write FP32 Gate/Up
for comparison; the production fused path writes only Q8_1.

## Down: full-NT shared activation, one weight decode per row

The old NC=2 entry-pair loop decoded each Down row once per pair:
ceil(nt/2) weight passes. It is removed.

The new kernel:
1. cooperatively stages all nt * 20 * 36 bytes of Q8_1 input once;
2. decodes one Down weight row/K block once;
3. applies that weight to every entry in a serial c loop, keeping only one
   five-word Q8_1 fragment live;
4. maintains the exact FP32 partial sums for each output row and entry.

For every enabled (NT,R,SW) combination the weight amplification is 1.00x.
R controls rows per subwarp; SW controls how K terms are partitioned across
8-lane banks. Neither causes a second weight decode.

The accumulator count differs by SW:
- SW8 preserves s, s16, and s8 as three simultaneous partials per
  row/entry. s24 is RN-added into s8; final order is
  RN(RN(s,s16), RN(s8,s24)).
- SW16 partitions the two 8-lane banks: bank0 forms RN(s,s16), bank1
  forms RN(s8,s24), then bank0 RN-adds the two partials.
- SW32 partitions those four partials across four 8-lane banks and combines
  them in the same order. SW16/32 therefore need one accumulator per
  row/entry/lane, while SW8 needs three.

Source budget:
SW8: 3*R*NT + 34 registers/thread;
SW16/32: R*NT + 34.
GU sequential source budget is 4*NT accumulators + 5 decoded-weight words +
5 activation words + 8 decode temporaries + 12 address/control + 1 result.
The mixed kernel's paired branch has a 60-word maximum for NT=3/4/6.
Only shapes at or below 64 are compiled into the dispatch matrix. Unsupported
shapes are rejected before launch; they do not silently run a re-decode
variant.

### Complete Down NT × R × SW matrix

Each enabled cell shows weight amplification / source regs / static SMEM.
Every disabled cell is deliberately absent from production dispatch.

| R / SW | NT=1 | NT=2 | NT=3 | NT=4 | NT=6 | NT=8 |
|---|---|---|---|---|---|---|
| R2 / SW8 | 1.00x / 40 / 4,816 B | 1.00x / 46 / 5,536 B | 1.00x / 52 / 6,256 B | 1.00x / 58 / 6,976 B | **DISABLED (70 regs)** | **DISABLED (82 regs)** |
| R2 / SW16 | 1.00x / 36 / 4,816 B | 1.00x / 38 / 5,536 B | 1.00x / 40 / 6,256 B | 1.00x / 42 / 6,976 B | 1.00x / 46 / 8,416 B | 1.00x / 50 / 9,856 B |
| R2 / SW32 | 1.00x / 36 / 4,816 B | 1.00x / 38 / 5,536 B | 1.00x / 40 / 6,256 B | 1.00x / 42 / 6,976 B | 1.00x / 46 / 8,416 B | 1.00x / 50 / 9,856 B |
| R4 / SW8 | 1.00x / 46 / 4,816 B | 1.00x / 58 / 5,536 B | **DISABLED (70 regs)** | **DISABLED (82 regs)** | **DISABLED (106 regs)** | **DISABLED (130 regs)** |
| R4 / SW16 | 1.00x / 38 / 4,816 B | 1.00x / 42 / 5,536 B | 1.00x / 46 / 6,256 B | 1.00x / 50 / 6,976 B | 1.00x / 58 / 8,416 B | **DISABLED (66 regs)** |
| R4 / SW32 | 1.00x / 38 / 4,816 B | 1.00x / 42 / 5,536 B | 1.00x / 46 / 6,256 B | 1.00x / 50 / 6,976 B | 1.00x / 58 / 8,416 B | **DISABLED (66 regs)** |

The static SMEM formula is 4096B LUT + NT*20*36B Q8_1.
NT=8 stages 5,760 B of activations and uses 9,856 B total. The R2/SW16
or R2/SW32 path is retained at NT=8; R4/NT8 and R2/SW8/NT8 are rejected.
R4/SW8 is retained only through NT=2; R2/SW8 only through NT=4.

Down counter assertion per expert group:
2560 output rows * 5 TQ2_T K blocks weight loads, independent of NT, R and
SW. The counter is incremented at the actual Split<144>::load site by one
lane per 8-lane bank. The benchmark asserts exactly 12,800 loads for one
expert group. The two-group offset test asserts 25,600.

## TQ2_T storage and coalescing

- Weight block size is 34 B. A 16-byte vector cast is invalid for arbitrary
  block offsets. All new kernels reuse Split<144>::load and the baseline
  8-lane mapping; no new unaligned vector access is added.
- The 2-byte trellis fields advance with a 34-byte stride, so consecutive
  blocks alternate alignment modulo 16/32. The 8-lane accesses retain the
  same sector footprint as the baseline. Entry pairing is gone; no weight
  transaction is repeated to save activation reads.
- The LUT remains the baseline 4,096 B staged codebook. Random hash indices
  can still conflict; no unsupported zero-LUT-conflict claim is made.
- Shared Q8_1 uses 9 words per block. For one fixed word, the 8-lane
  activation offsets are 1,5,10,14,19,23,28,32 modulo 32, which are
  distinct banks. The paired lane reads of each scale are broadcasts.
  SW16/32 retain the same 8-lane bank layout.
- All new static shared-memory values are shown in the two matrices above.
  Verify actual bank transactions and LUT conflicts with Nsight Compute.

## Production dispatch and tests

- GU: STRATA_TQ2_GPU_GU_PAIR=1 enables the fused path. cap_entries selects
  the smallest NT capacity in {1,2,3,4,6,8}; larger capacities fall back.
  Actual group NT<=2 takes the paired branch; wider groups use sequential
  Gate then Up.
- Down: STRATA_TQ2_GPU_DOWN_ROWS=2|4 and
  STRATA_TQ2_GPU_DOWN_SUBWARP=8|16|32. The runtime shape/resource gate
  rejects all matrix cells marked disabled.
- Counting is off by default. The benchmark enables a COUNT=true kernel
  instantiation to count actual weight-load/decode sites, validates exact
  output and 1.00x counts, then disables counting and times the production
  COUNT=false graph. The counters are not on the production hot path.
- tq2_ampere_bench --scan tests nt=1,2,3,4,6,8: raw GU element parity,
  fused Q8_1 byte parity, full expert parity, all enabled Down shapes,
  explicit disabled-shape refusal, nonzero entry offsets, two group strides,
  permuted routing and untouched output sentinels. It prints numRegs,
  localSizeBytes, sharedSizeBytes, CUDA Graph microseconds, max_abs_diff,
  relative_rms and exact decode counters. Every optimized path requires
  both numerical errors to be exactly zero.
- CMake registers tq2_ampere_parity for CMAKE_CUDA_ARCHITECTURES=86.

## Local RTX 3080 acceptance

Cloud did not run nvcc/ptxas and has no RTX 3080 or Compute Sanitizer.
The static budgets above are not ptxas reports and do not prove zero spill.
Do not merge or enable production switches until the following pass locally:

~~~sh
cmake -S engine -B build-tq2-sm86 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_TESTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCMAKE_CUDA_FLAGS=-Xptxas=-v
cmake --build build-tq2-sm86 --target tq2_ampere_bench -j 2>&1 | tee tq2-ptxas.log
ctest --test-dir build-tq2-sm86 -R tq2_ampere_parity --output-on-failure
build-tq2-sm86/tq2_ampere_bench --scan | tee tq2-sm86-scan.log
for tool in memcheck racecheck synccheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 1 \
    build-tq2-sm86/tq2_ampere_bench --check
done
~~~

Acceptance requires ptxas 0 stack frame / 0 spill stores / 0 spill loads
for every enabled production instantiation, runtime numRegs<=64,
localSizeBytes==0, exact parity, exact 1.00x counters, and clean
memcheck/racecheck/synccheck. A missing SM86 returns CTest skip code 77,
not PASS. Real end-to-end speedup and PCIe/VRAM impact remain unmeasured.
