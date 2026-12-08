# Gyro-M TQ2_T SM86: fused GU and multi-row Down

Audit base: 07382b23468c5fe9aa2c899a63bce02ac9cde65c
(prod/looped-gyro-m-opt). This is an experimental Draft, not a performance
result. No nvcc, ptxas, RTX 3080 or Compute Sanitizer was available in the
cloud. All resource/bit-exact/performance results remain acceptance gates.

## Build / hard acceptance

~~~sh
cmake -S engine -B build-tq2-sm86 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_TESTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCMAKE_CUDA_FLAGS=-Xptxas=-v
cmake --build build-tq2-sm86 --target tq2_ampere_bench -j 2>&1 | tee tq2-ptxas.log
ctest --test-dir build-tq2-sm86 -R tq2_ampere_parity --output-on-failure
build-tq2-sm86/tq2_ampere_bench --scan | tee tq2-sm86-scan.log
compute-sanitizer --tool memcheck --error-exitcode 1 build-tq2-sm86/tq2_ampere_bench --check
compute-sanitizer --tool racecheck --error-exitcode 1 build-tq2-sm86/tq2_ampere_bench --check
compute-sanitizer --tool synccheck --error-exitcode 1 build-tq2-sm86/tq2_ampere_bench --check
~~~

Check every new kernel's ptxas entry for 0 stack frame / 0 spill stores /
0 spill loads; runtime must report numRegs <=64 and localSizeBytes ==0.
The executable exits nonzero if any requested variant fails resources,
dispatch counters, or numerical parity. No SM86 is an explicit CTest skip
(exit 77), not a pass. Scan output records microseconds and actual function
attributes; choose the fastest passing shape per nt, not the fastest failure.

## Dispatch audit: production 07382b234

TQ2_T = GGML type 144; qk=128, ipb=8, step=4; weight block=34 B.
GU K=2560 has 20 blocks/160 calls, 640 rows each for gate and up.
Down K=640 has 5 blocks/40 calls, 2560 rows. Baseline default SM86
(tq_sub8_on(), split enabled, old kernels off, grouped v1 off):

| nt | GU template / entry chunks | Down template / entry chunks |
|---:|---|---|
| 1 | native_gu_multi_kernel<144,true,true>, 1 | native_down_multi_kernel<144,true,true>, 1 |
| 2 | same, 2 | same, 2 |
| 3 | same, 3 | same, 3 |
| 4 | same, 4 | same, 4 |
| 6 | same, 4+2 | same, 4+2 |
| 8 | same, 4+4 | same, 4+4 |

GU: 256 threads, 8-lane subwarp, 32 rows/CTA, 40 CTAs/group,
4 KiB staged LUT. Down: 256 threads, 8-lane subwarp, 32 rows/chunk,
default four row chunks/CTA (20 CTAs/group); 4096+2880=6976 B source
static shared. Exact registers and compiler-reported shared/local storage
must be measured using cudaFuncGetAttributes. The old
STRATA_TQ_AMPERE_ROWS symbol is absent from this baseline iq_kernels.cu.
If tq_sub8_on() is disabled, GU may take full-warp multi paths; if
split is disabled, native per-entry paths. These are not the measured
default reference.

## Paired GU + register SwiGLU + CTA Q8_1

launch_gu itself does not fuse SwiGLU. native_expert_grouped calls
swiglu_q8_1_entries_kernel after GU writes FP32 gate/up, unless a distinct
fused path runs. launch_gu_swiglu requires 80 dots (16-lane), excludes
Gyro-M's 160 dots. The new opt-in intercepts the grouped production
GU stage before that legacy branch; phase 0 and phase 1 write Q8_1 only.
Phase 3 is a separate raw GU diagnostic instantiation, not a production
global-memory round trip.

256 threads = 32 subwarps of 8 lanes; a CTA owns 32 consecutive hidden
columns. Each subwarp interleaves gate/up weight decode and shares q8_1
activation fragments. The exact baseline 4x5 partial sum tree and XOR
4,2,1 reduction are retained. Each selected sub-lane computes
__fmul_rn(g/(1+__expf(-g)),u) in registers. Shared sh[2][32] transposes
the 32 hidden values to a full warp; q8_1_store uses the same warp lane
order, max, sum and finite quantizer as baseline. No cross-CTA dependency;
two CTA barriers protect the tile. Writes to sh are to different banks;
reads are contiguous. 4096+256=4352 B source static shared for fused GU
(the compiler may elide sh for raw GU). No FP32 GU or H is written in
the fused path. Scratch ABI is unchanged.

nt=1/2 -> 1/2, nt=3 -> 2+1, nt=4 -> 2+2, nt=6 -> 2+2+2.
nt>6 -> per-entry separate baseline row dots within the same CTA followed
by fused Q8_1, explicitly counted as fallback entries. This does not
claim to time the original baseline kernel for nt>6. Splitting nt=4/6
trades repeated weight decode/load instructions for a bounded live set;
no claim of speedup until measured.

## Down

CTA cooperatively copies up to 8 entries (5760 B) into shared once per
expert tile, then computes in entry pairs; all nt in the scan fit one
copy. The 4-entry input is 2880 B (2.8125 KiB), not 2.6 KiB. Baseline
already stages up to four entries. New source shared=4096+5760=9856 B.
Each subwarp owns R contiguous output rows. The one decoded weight lane
is kept live per row and the two q8_1 fragments are reused across R.
SW8 has two partial accumulators per row/entry; SW16 splits those between
two banks; SW32 splits four partial groups and combines in baseline order.
The explicit RN additions prevent contraction across baseline's separate
partial sums. Actual numerical equivalence must be tested.

| R | SW | rows/CTA | row CTAs/group |
|---:|---:|---:|---:|
| 1 | 8 | 32 | 80 |
| 1 | 16 | 16 | 160 |
| 1 | 32 | 8 | 320 |
| 2 | 8 | 64 | 40 |
| 2 | 16 | 32 | 80 |
| 2 | 32 | 16 | 160 |
| 4 | 8 | 128 | 20 |
| 4 | 16 | 64 | 40 |
| 4 | 32 | 32 | 80 |

R=1 is benchmark-only; R=2/4 runs the real environment dispatch. All
supported row tiles divide 2560, and GU tiles divide 640 exactly; no
partial warp in these shapes. Other layouts are explicitly refused.
A separate arbitrary-tail kernel is not provided. The boundary regression checks every output column, poisoned untouched destination row, two groups striding over one grid row, nonzero first entry, permuted token/output routing, and explicit rejection of 2559/639 tail shapes. The two groups reuse the same synthetic blob, not distinct production expert weights.

## Register design (32-bit words, estimates, not a ptxas report)

All new global functions use __launch_bounds__(256,4). GA102 has 65536
32-bit registers and at most 48 resident warps; 4x256 threads at 64
registers = 65536 (32 warps, 66.7% occupancy). Actual allocation
granularity, shared, and hardware scheduler constraints may reduce it.

| GU nt | entry tile | accum | decoded G/U | activation | decode temporaries | result | addr/control | estimated total |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 8 | 10 | 5 | 8 | 2 | 17 | 50 |
| 2 | 2 | 16 | 10 | 5 | 8 | 4 | 17 | 60 |
| 3 | 2+1 | 16 | 10 | 5 | 8 | 4 | 17 | 60 |
| 4 | 2+2 | 16 | 10 | 5 | 8 | 4 | 17 | 60 |
| 6 | 2+2+2 | 16 | 10 | 5 | 8 | 4 | 17 | 60 |

| Down R | SW | partial accum | decoded | activation | decode temps | addr/control | reduction/store | estimated total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 8 | 8 | 5 | 10 | 8 | 20 | 4 | 55 |
| 2 | 16 | 4 | 5 | 10 | 8 | 20 | 4 | 51 |
| 2 | 32 | 4 | 5 | 10 | 8 | 20 | 4 | 51 |
| 4 | 8 | 16 | 5 | 10 | 8 | 20 | 4 | 63 |
| 4 | 16 | 8 | 5 | 10 | 8 | 20 | 4 | 55 |
| 4 | 32 | 8 | 5 | 10 | 8 | 20 | 4 | 55 |

These are explicit source live-value budget allocations, not a proof of
compiler liveness or register allocation. The compiler may overlap or
extend lifetimes and spill to obey launch bounds. Actual loaded function
attributes gate every experimental production launch (per device and
instantiation, cached per host thread); exceeding 64 or nonzero
localSizeBytes visibly falls back. Benchmark preflight prints rejected
attributes and fails rather than timing a fallback as the tuned variant.
No unconditional claim of zero spill before ptxas/SM86 validation.

## Storage and bank audit

Split<144> derives from SplitTq<144>; tq_load<144> uses tq_states4:
two aligned 16-bit loads per lane from qs16 (4-byte stride between lanes),
one preceding circular byte from qs, and a 16-bit block scale. A 34-byte
block advances by 2 modulo 32/16; no 16-byte vector cast is valid at
all blocks. An 8-lane 2-byte load instruction spans 30 bytes; depending
on start offset that footprint touches one or two 32-byte sectors. The
scale is broadcast within the subwarp; previous-byte loads wrap at
lane 0. GU rows are 680 B apart, Down rows 170 B apart, so different
row subwarps generally issue disjoint sectors. New kernels reuse the
same decoder and same 8-lane weight mapping rather than issuing
misaligned vector loads. Wider Down subwarps use 8-lane banks, with
different K blocks selected per bank. Entry pairing can repeat the
same transactions across entry tiles; no claim of lower total DRAM
transactions without profiling. L1/L2 reuse is hardware-dependent.

The LUT is the same 2048 x uint16_t table, 4096 B, staged cooperatively
in 32-bit words. Hash selects arbitrary 16-bit entries, so distinct
addresses mapping to one bank can conflict. Zero LUT conflict cannot
be guaranteed; no added LUT layout or replication is used. The new
activation broadcast (not random LUT traffic) is provably conflict-free
for each scalar shared load under this mapping: for fixed K term and
entry, q8_1 has 9 words and t=0..7 reads word offsets
1,5,10,14,19,23,28,32 plus a common word index i (0..3).
Modulo 32 these are distinct. Repeated subwarp addresses are broadcasts.
The scale offsets 0,9,18,27 are distinct and repeated per pair.
SW16/32 execute the bank-specific term branches separately; within each
branch the same mapping holds. Cooperative staging writes contiguous
32-bit words. Check actual shared load transactions and LUT conflicts
with Nsight Compute on SM86; source analysis is not a SASS measurement.

## Interface reconciliation

| Baseline path / anchors | Feature contract |
|---|---|
| engine/src/kernels/cuda/iq_kernels.cu:710–795, 910, 1649–1660 | Reuse 34B ABI, Fmt<144>, TqLane, Split<144>, dp4a, scale and LUT. |
| iq_kernels.cu:1706–1759,1887–1915 | Preserve reference FP32 partial sum tree; compare exact outputs. |
| iq_kernels.cu:1998–2057,2154–2205,2426–2486 | Reuse grid staging; GU uses 8-lane pair, Down 8/16/32 banks. |
| iq_kernels.cu:3070–3116,3126–3193,4574–4618 | Reuse q8_1_store and rounded SwiGLU; legacy 80-dot fusion not eligible. |
| iq_kernels.cu:3726–3771,4542–4570,4623–4636 | Preserve baseline branches; opt-ins guard actual device, shape, staging, split, resources. |
| iq_kernels.cu:5877–5879,7085–7410 | Scratch layout and entry/group/stride signatures unchanged; fused GU writes hq at 3*fa. |
| engine/include/strata/kernels/iq_kernels.hpp:44–89,150–153 | NativeExpertLayout unchanged; additive resource/telemetry/benchmark launch APIs only. |
| engine/third_party/ggml/ggml-common-tq.h:18–23 | uint16 scale + 32 bytes, sizeof 34; checked by static_assert. |
| engine/include/strata/quant/strata-quant-common.h | q8_1 36B; GGML_COMMON_DECL_CPP for host benchmark. |
| engine/src/kernels/cuda/tq2_ampere.cuh | New kernels and host resource guard; no host APIs in device bodies. |
| engine/src/kernels/tq2_ampere_bench.cpp | Fixed seed, raw GU parity, byte-exact fused hq, isolated Down and full grouped phase-0 composition. Poison outputs before correctness launches; nonzero-offset/strided group regression and invalid-shape refusal. |
| engine/CMakeLists.txt:829–831 | CUDA benchmark follows existing GPU target link/include contract and CTest registration. |

Zero additional explicit cuda*Synchronize calls; the single preexisting
cudaStreamSynchronize in iq_kernels.cu remains. Benchmark waits on
event completion using cudaEventQuery outside timed graphs, then copies
outputs. Stats read/reset use synchronous symbol copies outside capture
and timing; these are not production launch synchronization.

Runtime defaults: STRATA_TQ2_GPU_GU_PAIR=0, STRATA_TQ2_GPU_DOWN_ROWS=0,
STRATA_TQ2_GPU_DOWN_SUBWARP=8. GU=1 and Down=2/4 are independent.
Do not enable either switch in production or increase pcie_share until
SM86 compile, ptxas, parity, sanitizer and realistic multi-expert/PCIe
end-to-end benchmarks pass.
