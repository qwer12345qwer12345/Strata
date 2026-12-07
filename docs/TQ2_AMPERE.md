# Gyro-M TQ2_T SM86 expert kernels

This opt-in path targets the Gyro-M native expert layout (TQ2_T, GGML type 144,
n_embd=2560, n_ff=640, 34 bytes per 128-weight block) on NVIDIA SM86.

## Build and run on an RTX 3080

Select SM86 explicitly for this acceptance build:

~~~sh
cmake -S engine -B build-tq2-sm86 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSTRATA_BUILD_TESTS=ON
cmake --build build-tq2-sm86 --target tq2_ampere_bench -j
ctest --test-dir build-tq2-sm86 -R tq2_ampere_parity --output-on-failure
build-tq2-sm86/tq2_ampere_bench --scan
~~~

--check (also registered with CTest) compares the default TQ2_T grouped
kernels with the opt-in kernels for nt=1,2,3,4,6,8. --scan adds a CUDA
Graph timing sweep. Both report max absolute error, relative RMS, actual
dispatch counters, and runtime cudaFuncGetAttributes resource data:
registers/thread, local bytes/thread, static shared bytes/block, and max threads.

## Runtime switches

All switches are opt-in and default to the existing path:

- STRATA_TQ2_GPU_GU_PAIR=1: paired Gate/Up TQ2_T kernel. Per-expert groups
  with 1–6 entries use the paired path; a group larger than 6 takes the
  in-kernel baseline fallback. The launch and actual paired/fallback entry
  counts are exposed by native_expert_tq2_gpu_stats().
- STRATA_TQ2_GPU_DOWN_ROWS=2 or 4: independent Down multi-row kernel.
- STRATA_TQ2_GPU_DOWN_SUBWARP=8, 16, or 32: lane-group width for the
  Down multi-row kernel (default 8).

The dispatch guard requires CUDA SM86, TQ2_T type 144, the 2560/640 shape,
no nibble/tail/Hadamard layout, and the existing TQ staging controls to permit
the subwarp path. If a requested switch is invalid or the guard does not pass,
a diagnostic is emitted and the original launcher remains active. The kernels
preserve the baseline TQ2_T FP32 addition tree; the test requires
bit-exact output (max-abs = 0 and relative-RMS = 0).


## Static interface audit against production baseline 07382b234

The baseline review used the exact production commit 07382b234 (full SHA
07382b23468c5fe9aa2c899a63bce02ac9cde65c), not the moving default branch.

| File / baseline anchors | Baseline interface and verified contract | Feature-branch reconciliation |
|---|---|---|
| engine/src/kernels/cuda/iq_kernels.cu:910, 993 | Fmt<144> is qk=128, ipb=8, step=4; kTqType includes 144/145/146. | New dispatch is guarded specifically to type 144 and Gyro-M 2560/640. |
| engine/src/kernels/cuda/iq_kernels.cu:1649–1660, 1706, 1887 | kSplit<144>, Split<144>, row_dot_40_sub8 and row_dot_160_sub8 define the existing TQ trellis decode and FP32 reduction order. | New kernels reuse Split<144>::load and preserve the baseline dp4a / accumulation / shuffle order. |
| engine/src/kernels/cuda/iq_kernels.cu:2057, 2154, 2426 | IqGridWords<144,true> is 1024 uint32 words; native_gu_multi_kernel and native_down_multi_kernel are the baseline grouped kernels. | New kernels stage the same TQ lookup table; Down also stages the same four-entry q8_1 tile. |
| engine/src/kernels/cuda/iq_kernels.cu:4542–4570 | launch_gu<144> selects `native_gu_multi_kernel<144,true,true>` on the default SM86 TQ subwarp path. | STRATA_TQ2_GPU_GU_PAIR is checked before the legacy launcher, with explicit shape/SM/legacy guards and a visible fallback. |
| engine/src/kernels/cuda/iq_kernels.cu:4623–4636 | launch_down<144> selects `native_down_multi_kernel<144,true,true>` when TQ subwarp/staging is enabled. | STRATA_TQ2_GPU_DOWN_ROWS selects the independent R=2/4 kernel; invalid requests or failed guards are counted and logged. |
| engine/include/strata/kernels/iq_kernels.hpp:44–69, 85–88 | NativeExpertLayout owns gu_type/d_type, n_embd/n_ff, gu_row/d_row, up_off/down_off, bytes, tail_off, had_block, gu_nib and d_signs; the grouped/scratch/quantizer signatures are unchanged. | Only additive telemetry/resource declarations and benchmark-only direct baseline/tuned Down launchers were added; NativeExpertLayout and existing grouped-kernel, quantizer and scratch-size signatures were not changed. |
| engine/third_party/ggml/ggml-common-tq.h:18–23 | block_tq2_t is uint16 scale + 32 trellis bytes; static_assert sizeof == 34. | Benchmark validates 34-byte block, 680-byte GU rows and 170-byte Down rows before launching. |
| engine/CMakeLists.txt:829–831 | Existing native expert benchmark links strata_kernels, strata_kernels_cpu, strata_artifact and the GPU runtime. | New CUDA-only tq2_ampere_bench target follows the same link/include contract and registers tq2_ampere_parity. |

### Default SM86 baseline dispatch by entry count

Under the baseline default controls (old-kernel mode off, split enabled,
TQ subwarp enabled, staged grid enabled), the dispatch does not change its
kernel template with nt; it changes only the number of four-entry iterations:

| nt | Gate/Up kernel | GU subwarp / row tile | GU entry chunks | Down kernel | Down subwarp / row chunks | Down entry chunks |
|---:|---|---|---:|---|---|---:|
| 1 | `native_gu_multi_kernel<144,true,true>` | 8 lanes, 32 rows/CTA, 40 CTAs | 1 | `native_down_multi_kernel<144,true,true>` | 8 lanes, 4 x 32-row chunks/CTA, 20 CTAs | 1 |
| 2 | same | same | 1 | same | same | 1 |
| 3 | same | same | 1 | same | same | 1 |
| 4 | same | same | 1 | same | same | 1 |
| 6 | same | same | 2 (4+2) | same | same | 2 (4+2) |
| 8 | same | same | 2 (4+4) | same | same | 2 (4+4) |

Baseline static shared memory is 4,096 bytes for Gate/Up (the staged TQ
lookup table), and 6,976 bytes for Down (4,096-byte lookup table plus the
2,880-byte four-entry q8_1 activation tile). Register counts are not a
source-level constant; the benchmark queries numRegs/localSizeBytes/
sharedSizeBytes/maxThreadsPerBlock from the loaded CUDA functions.

The historical `STRATA_TQ_AMPERE_ROWS` symbol is absent from both the target
baseline iq_kernels.cu and this feature branch. It is not a live dispatch
condition in 07382b234. This implementation therefore does not assume that
the historical switch is active; it adds two independent, explicit TQ2_T
switches at the current launch_gu/launch_down dispatch points.

### Static safety checks

- The baseline and feature branch have the same number of explicit
  cuda*Synchronize calls in iq_kernels.cu: one pre-existing
  cudaStreamSynchronize; this PR adds zero.
- The new device functions contain no host std:: APIs, host runtime calls,
  dynamic allocation, or host-only control objects. Host environment parsing,
  atomics, logging and cudaFuncGetAttributes remain in host functions.
- The public NativeExpertLayout structure and existing grouped-kernel,
  quantizer and scratch-size signatures are unchanged. Added APIs are
  telemetry/resource queries plus one explicitly benchmark-only direct Down
  launcher for the full R=1/2/4 x Subwarp=8/16/32 scan.
- Cloud environment: nvcc is not installed; no CUDA compilation, ptxas
  resource extraction, RTX 3080 execution, or Compute Sanitizer run was
  performed. These are explicit hardware acceptance gates, not claimed tests.


### New-kernel row tiles

The paired GU kernel uses 8-lane subwarps and 32 paired rows per CTA
(20 row CTAs per group for n_ff=640), with the 4 KiB staged TQ table.
For Down, each CTA owns one R-by-subwarp tile; there is no inherited
`STRATA_TQ_ROWCH` row-loop multiplier. R=1 is benchmark-only (the production
environment switch continues to expose R=2/4); R=2/4 are the production opt-ins:

| R | Subwarp | Rows/CTA | Row CTAs for n_embd=2560 | Static shared |
|---:|---:|---:|---:|---:|
| 1 | 8 | 32 | 80 | 6,976 B |
| 1 | 16 | 16 | 160 | 6,976 B |
| 1 | 32 | 8 | 320 | 6,976 B |
| 2 | 8 | 64 | 40 | 6,976 B |
| 2 | 16 | 32 | 80 | 6,976 B |
| 2 | 32 | 16 | 160 | 6,976 B |
| 4 | 8 | 128 | 20 | 6,976 B |
| 4 | 16 | 64 | 40 | 6,976 B |
| 4 | 32 | 32 | 80 | 6,976 B |

All Down variants process entries in chunks of up to four. The benchmark first
captures phase-1 SwiGLU to materialize the exact q8_1 Down input, then times
the audited baseline Down kernel and each tuned Down kernel in separate graphs.
R=2/4 uses the production launch_down<144> environment dispatch; R=1 uses
the benchmark-only direct launcher.
It asserts exactly nt paired GU entries for nt<=6, nt GU fallback entries for
nt=8, and nt Down entries per graph replay.

## Resource interpretation

The staged paired Gate/Up kernel uses the 4 KiB TQ lookup table in shared
memory. The staged Down kernel uses the same 4 KiB table plus the existing
four-entry q8_1 activation tile (2,880 bytes), for 6,976 bytes static shared
memory per CTA. Register and local-memory values are compiler/device build
attributes and are printed by the benchmark; they must not be guessed from
source. The cloud review does not substitute for nvcc, ptxas, or Compute
Sanitizer validation on the RTX 3080.
