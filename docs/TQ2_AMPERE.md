# Gyro-M TQ2_T SM86 expert kernels

This opt-in path targets the Gyro-M native expert layout (TQ2_T, GGML type 144,
n_embd=2560, n_ff=640, 34 bytes per 128-weight block) on NVIDIA SM86.

## Build and run on an RTX 3080

Select SM86 explicitly for this acceptance build:

\`\`\`sh
cmake -S engine -B build-tq2-sm86 \\
  -DSTRATA_ENABLE_CUDA=ON \\
  -DCMAKE_CUDA_ARCHITECTURES=86 \\
  -DSTRATA_BUILD_TESTS=ON
cmake --build build-tq2-sm86 --target tq2_ampere_bench -j
ctest --test-dir build-tq2-sm86 -R tq2_ampere_parity --output-on-failure
build-tq2-sm86/tq2_ampere_bench --scan
\`\`\`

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
preserve the baseline TQ2_T FP32 addition tree; the test enforces max-abs
<=1e-6 and relative-RMS <=1e-7.

## Resource interpretation

The staged paired Gate/Up kernel uses the 4 KiB TQ lookup table in shared
memory. The staged Down kernel uses the same 4 KiB table plus the existing
four-entry q8_1 activation tile (2,880 bytes), for 6,976 bytes static shared
memory per CTA. Register and local-memory values are compiler/device build
attributes and are printed by the benchmark; they must not be guessed from
source. The cloud review does not substitute for nvcc, ptxas, or Compute
Sanitizer validation on the RTX 3080.
