# Looped Qwen3.8-Flash-Next Adapter (`--loop-adapter`)

Opt-in support for running **Looped `Qwen3.8-Flash-Next` (125B-A6B MoE + 51.2B PLE N-gram, `qwen4_exp`)** adapters directly inside Strata's RAM-offloaded CUDA engine.

With no adapter flag, Strata runs the stock 48-layer forward path. The upstream
[alesha-pro/Looped-Qwen3.8-Flash-Next checkpoint](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)
ships `ckpt_final.safetensors` and a companion `ckpt_final.json`. Keep the two
files together. Saved sessions are identified by the adapter inputs, the pass
count, and LoopCD weight in addition to the base model and its settings.

## CLI Options

- `--loop-adapter FILE`: path to the Looped adapter `.safetensors` checkpoint (reads optional sibling `.json` metadata for `core_start`, `core_end`, `coda_lora_layers`, `lora_alpha`, `t_max`, `mode`).
- `--loop-passes N`: number of recurrent passes `T` over the core layers `[core_start, core_end)` (default `2` when `--loop-adapter` is set; supports `2..8`).
- `--loop-cd-omega F`: optional ratio-preserving LoopCD-Hidden weight applied after the final recurrent pass (default `0.0`).

## Architecture & Memory

- **Zero weight duplication:** extra core passes (`p = 1 .. T-1` over layers `16..31`) reuse the exact same quantized dense weights, VRAM expert cache, and RAM-offloaded MoE experts as pass `0`.
- **Per-pass isolated state:** `SessionState` allocates distinct GDN recurrent/conv states (`+(T-1) * 12`) and QSA KV/indexer states (`+(T-1) * 4`) for extra core passes so recurrent refinement never aliases pass `0` memory.
- **Bit-exact FP32 recurrence & LoRA math:**
  - `HCWorkspaceEntry`: 4-stream grouped RMSNorm (`eps = 1e-6`), per-stream RMS-matched anchor interpolation, and pre-folded `(p_idx, rem_idx)` low-rank entry gate.
  - `HCCrossPassMixer`: per-step 4-stream grouped RMSNorm + low-rank cross-pass delta with pre-folded `gamma` and `delta_kappa`.
  - Pre-folded per-pass LoRAs on all core projections (GDN `qkv/z/a/b/out`, QSA `q/k/v/o`, MoE router `gate`, shared expert `gate/up/down`) plus coda LoRAs on layers `32..39`.
  - Adapter VRAM footprint: `~268 MiB` FP32 for `T = 2`.
- **Both paths covered:** chunked prompt prefill (`Prefill`, cuBLAS-accelerated LoRA/Mixer/WorkspaceEntry GEMMs) and CUDA-graph decode (`Verifier`).
- **Cyclic multi-GPU splits:** with `--layer-split`, a cut may land anywhere, including inside the recurrent core `(core_start, core_end)`. The core's extra passes then hop between GPUs: each decode window and each prompt chunk visits the stages in turn, and only the stages that own core layers are visited again on each extra pass. The rows (plus the `m_prev` checkpoint the next pass needs) cross over pinned host memory. Every pass keeps its own isolated GDN/QSA state, so a GPU never reads another pass's memory. `--layer-split auto` knows the core layers cost `T` times a plain layer and places the cut to balance that, e.g. `K=25` on two equal RTX 3090s with `T=2`.
- **Full Strata stack compatibility:** works seamlessly with Strata's 8-channel resident RAM expert arena, `--ple-io ram|direct`, `--expert-cache auto`, `--kv int8`, `DFlash2` speculative drafting (`--draft dflash2 --spec 4`), and multi-GPU `--layer-split` (manual cuts and `auto`, with cuts inside or outside the core; measured on 2 GPUs).

## Example (Single GPU + RAM Expert Arena + DFlash2)

```bash
STRATA_HC_Q8=1 STRATA_ROUTE_TAIL_SKIP=0 STRATA_NO_LARGEPAGES=1 \
./strata \
  --pack /path/to/packs/ud-iq4_xs \
  --native /path/to/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf \
  --ple-gguf /path/to/Qwen3.8-Flash-Next-UD-IQ4_XS-00004-of-00004.gguf \
  --expert-profile terminal/data/expert-profile.bin \
  --expert-cache auto \
  --prefill auto \
  --max-context 32768 \
  --kv int8 \
  --mtp /path/to/mtp/rt \
  --draft dflash2 \
  --draft-model /path/to/qwen3.8-flash-next-dflash2.q4_0-selq4.pack \
  --mtp-draft-vocab /path/to/draft_vocab.bin \
  --spec 4 \
  --draft-conf 0.5 \
  --gpu 0 \
  --loop-adapter /path/to/ckpt_final.safetensors \
  --loop-passes 2 \
  --tokens-file prompt_tokens.txt \
  --max-new 512
```

## Multi-GPU (cyclic layer split)

For multi-GPU OpenAI-compatible serving (`--serve` / `serve.server`), list the GPUs and let the split balance the recurrent core:

```bash
  --gpu 0,2 --layer-split auto
```

Any free GPUs can be listed (`--gpu 0,1`, `--gpu 0,2`, ...). With `--loop-adapter` active, `auto` weighs the core layers `[core_start, core_end)` by `T` and cuts where the per-decode-window time balances. On two equal cards that is near the middle of the core: `K=25` on two RTX 3090s with `T=2`. A manual `--layer-split K` is accepted too, including values inside the core. The itinerary is built for 3 and 4 GPUs as well, but only 2 GPUs have been measured. When free VRAM is short, `auto` first shares the layers by free memory and skips this search.

With `--loop-adapter`, `--batch` stops at start and `--pipeline-windows` is turned off, wherever the cut is. A cut inside the core also cannot be used with `--split-device 0` (stops at start with a message) or `STRATA_SPLIT_OVERLAP` (turned off).

Measured on 2× RTX 3090 (GPU 0 and 2), IQ4_XS + RAM expert arena + DFlash2, `--loop-passes 2`, a 17.3K-token prompt, 512 new tokens:

| Setup | Prompt (tok/s) | Decode (tok/s) |
|---|---|---|
| One GPU | 2125-2155 | 79-80 |
| `--layer-split 32` (core on one card, previous build) | 1936-1941 | 87-92 |
| `--layer-split 24` (cyclic) | 2089-2125 | 98-101 |
| `--layer-split auto` (picked `K=25`, cyclic) | 2128-2149 | 98-100 |

Decode gains about a quarter over one card. Prompt reading is at one card's speed: an earlier stage can start chunk c+1 while the last stage finishes chunk c, but the core's repeated visits on each GPU still make the stages mostly take turns.

## Single RTX 3080 validation

On an RTX 3080 12 GB and 64 GB host, the CUDA build ran Gyro-M TQ2_0
with INT8 KV, 262,144 context slots, BF16 PLE and stock DFlash2. Both
arms cold-read the same 48,564 prompt tokens and replayed the same 624
output tokens before scoring the original premature stop position.

| Mode | EOS probability | Prefill (tok/s) | Decode (tok/s) | Accepted drafts |
|---|---:|---:|---:|---:|
| Stock | 30.9% | 1349.1 | 59.1 | 219 / 327 |
| Alesha-pro checkpoint, T=2 | 9.0% | 1098.3 | 41.7 | 225 / 341 |

The looped engine warmed all configured verification widths up to 16
with batched GDN commit over every allocated pass. It used 4.13 GiB of
pinned K/V memory and held 2,290 GPU experts. Stock used 3.09 GiB and
held 2,741 GPU experts. The replay measures one stop position at a fixed
output prefix.

A later run enabled scheduled KV prefetch for each pass, using the same
single staging pool. It staged 224 prefixes during the same cold replay.
Prompt time was 38.7 s versus 44.2 s in the earlier Looped run. PLE I/O
timing also varied between the runs, so the full difference includes
storage variation. EOS probability was 9.1% at the same position.

The instrumented prompt spent 11.8 s waiting for expert copies and 10.0 s
in expert gate/up GEMM. Decode averaged 37.9 ms per window, including
16.0 ms computing CPU experts, 15.1 ms waiting for the GPU to reach the
routing point and 1.4 ms drafting.

## Output projection layout on Ampere

The CUDA loader stores the FP32 output matrices with adjacent outputs
contiguous. Narrow decode kernels accumulate each output in the same
order, and cuBLAS consumes the same layout for prefill.

On an RTX 3080 12 GB, a CUDA graph microbenchmark rotated across four
matrices of each shape. All tested narrow outputs were bitwise equal.
The 256-row cuBLAS output comparison had zero maximum absolute error
on the test inputs.

| Kernel and shape | Rows | Before (µs) | After (µs) |
|---|---:|---:|---:|
| Cross-pass mixer, 10240 × 128 | 2 | 36.21 | 8.97 |
| Cross-pass mixer, 10240 × 128 | 4 | 53.99 | 10.38 |
| LoRA output, 10240 × 16 | 2 | 3.57 | 2.02 |
| cuBLAS output, 10240 × 128 | 256 | 46.27 | 53.16 |

These times cover individual projections. Serving latency also depends
on expert execution and weight transfers. The layout follows the same
GPU memory access principle as the transposed decode path documented by
[ninfer-all](https://github.com/iamwavecut/ninfer-all/blob/master/docs/qwen3-8-flash-next.md).

## Decode diagnostics on a single RTX 3080

- `STRATA_PCIE_HOT_PROBE=1` probes the link once more after 12 decode windows
  using automatic PCIe routing. It uses a temporary 16 MiB buffer and retains
  the better of the startup and hot readings. An explicit `--pcie-frac` still
  controls the share when set.
- `STRATA_EXPERT_PROFILE_CPU_COST=1` with `--expert-profile-save` ranks experts
  using their observed routing frequency and the CPU time per miss in their
  physical layer, divided by its expert size. Both passes contribute routing
  counts. The ranking takes effect when a later start loads that profile.
- `STRATA_LOOP_STEP_TIMING=1` reports each step of single-group decode
  windows, with separate records for both visits to the recurrent layers.
  `host_wait` measures the wait for the GPU to reach routing. `host_pool`
  includes planning and CPU expert dispatch. The GPU expert interval also
  includes time spent waiting for CPU rows. These intervals overlap.
- `STRATA_L2_PF=1` prefetches the dense weights of the next step in execution
  order, including the jump from layer 31 back to layer 16. Layer numbers are
  zero-based. `STRATA_L2_PF_MIB` caps the amount prefetched per step.

An RTX 3080 12 GB desktop replay used the same expert seed, 8,192 prompt
tokens, and 416 forced output tokens in both runs. The verifier used the
Q4_0 DFlash2 draft with Q4 selector and the Looped T=2 adapter. Per-step
timing was enabled in both runs.

| L2 dense prefetch | Decode (s) | Host wait for routing (ms/window) | CPU expert compute (ms/window) |
|---|---:|---:|---:|
| Off | 11.151 | 14.58 | 19.01 |
| On, capped at 2 MiB | 11.226 | 14.46 | 19.10 |

In this pair of runs, the GPU attention/GDN interval fell from 9.99 to
9.87 ms/window, while the GPU expert interval, including waits and combine,
rose from 22.99 to 23.25 ms/window. The verifier records its shared-stream
join event after launching the prefetch kernel, so the current step's
combine also waits on that kernel. The driver's reported L2 is 6 MiB on
this card. A 2 MiB prefetch can compete with current-step data for cache
space. Isolating that effect would require cache counters or a separate
experiment on the join.

The extra visit to layers 16–31 took 4.44 ms/window of host routing wait
with prefetch off, compared with 3.19 ms/window for the first visit. On the
GPU, its mixer took 0.62 ms/window and its attention/GDN interval was
0.52 ms/window longer. The hot link probe read 25.2 GB/s in both runs,
close to the 25.3–25.4 GB/s startup readings. On a later desktop start,
the hot probe raised a 13.1 GB/s startup reading to 25.2 GB/s and automatic
routing moved the PCIe share from 0.10 to 0.35. The profile writer saved
a reordered profile after sampling over 116,000 CPU expert jobs per run.
The later start filled all 2,287 GPU slots from the L2-off run's profile.
The hit rate over daily workloads remains to be measured.

## CPU worker sizing for headless Looped Gyro-M

A component benchmark on a Core Ultra 7 270K Plus used 384 actual Gyro-M
TQ2_T experts, 7–10 misses per layer call, and a 230 µs gap between calls.
The host used one P-core. Each arm measured 1,600 calls after warmup.

| Pool workers | Median CPU time per layer (µs) | p90 (µs) |
|---|---:|---:|
| 15 (7 P-cores and 8 E-cores) | 300.3–300.5 | 354.4–355.8 |
| 19 (7 P-cores and 12 E-cores) | 256.3 | 300.3 |
| 23 (7 P-cores and 16 E-cores) | 238.5–241.4 | 634.4–942.3 |

The trial Linux UMWAIT port changed the 15-worker median by less than
1 µs. It raised average time from batch publication to worker wake from
0.27 to 1.13 µs. Moving quantization to the last gate/up task also left
the 19-worker median within 2 µs. The existing single-batch dependency
path ran at 299 µs in the instrumented 15-worker run, compared with 332 µs
when `STRATA_POOL_DEP=0` restored the two-phase path.

Moving from 15 to 19 workers reduced CPU layer time by about 15%.
If a headless Looped request spends half of its decode window in the
CPU pool, that ratio projects about 7.5% less time per window, or 8%
more throughput at equal tokens per window. This is a projection from
the component benchmark. Headless GPU timing and automatic PCIe
placement can change the CPU share. Use the same Looped model and
PCIe share to compare worker counts, and check tail latency as well
as tokens per second.

The headless startup check compares 15, 19 and 23 workers with the
ordinary pause loop, then repeats the 23-worker arm with Linux
UMWAIT in C0.1. Each arm starts with the same expert table, VRAM
slot count, PCIe share and prompts. The test engines listen on
loopback and use private scratch storage. The ordinary service
starts after the check, including when a trial fails.

The report records CPU expert-pool wall time, worker wake time and
time spent polling gate/up and quantization dependencies. The sum
of task time across threads, after subtracting those waits, includes
the native kernels, quantization and their memory accesses. It can
exceed the wall time because workers run in parallel. The RAPL
report gives package watts and joules per generated token over the
HTTP request, which includes prefill.

In a 23-worker component run with the timing enabled, dependency
polling accounted for roughly 11.5% of summed time inside tasks.
That share was similar with UMWAIT, which changes how workers wait
for a new batch. Package energy is a separate measurement.

The desktop and GRUB headless modes can use the same Looped
session archive if both have the same engine version, model and
adapter, KV layout and arithmetic settings. Worker count is outside
the session identity.

## Narrow CPU expert kernels

`STRATA_TQ_AVXVNNI_NARROW=1` selects fixed one- and two-token kernels
for the TQ2_T CPU expert path on AVX-VNNI. They use the same weights
and arithmetic order. Wider groups use the runtime-width kernel.

The same 19-worker component benchmark alternated the runtime-width
and fixed-width arms. This series changed the input activations between
calls. The median was 257.7–257.9 µs per layer for the runtime-width
kernel and 249.2–250.6 µs for fixed-width. Its p90 also fell, from
304.3–305.3 to 293.5–294.8 µs. A separate run compared all 3,435,520
FP32 expert outputs byte for byte.

A vector gather for the trellis state table increased median time
from 257 to 332 µs. Changing the state loads, reusing content-matched
activation expansions, and using F16C for the weight block scale each
changed the median by less than 1%. The fixed-width gain was measured
in the CPU pool. End-to-end headless throughput depends on how many
routed misses use the narrow shapes and how much of each window is
spent in that pool.

An offline CPU pool experiment used 21 workers and 384 actual Gyro-M
experts. Half the draws selected from a small hot set, and the other
half from all 384 experts. The experimental path replaced the hot
set's 34-byte TQ2_T blocks with the same decoded int16 values and scale
in 258-byte blocks. The sampled output checksums matched in each
paired comparison.

| Hot experts | Compressed p50 (µs/layer) | Expanded p50 (µs/layer) |
|---|---:|---:|
| 4 | 220–222 | 249–258 |
| 48 | 225 | 684–695 |

Each arm measured 1,600 layer calls with 7–10 expert jobs. Expansion
removes the state lookups and increases weight bytes about 7.6-fold
for each expanded expert. The larger working set is consistent with
the slowdown. This desktop component run measured layer wall time.
Production keeps the compressed rows.

## Headless worker results and long-session restore pressure

The headless Looped T=2 startup run used 2,240 GPU expert slots and a
fixed PCIe share of 0.35. The four arms each generated 768 tokens from
the same prompt. Their generated text sometimes differed.

| Worker count and wait | Decode (tok/s) | CPU pool (ms/window) | Neural width-4 p95 (ms) | CPU package joules/token |
|---|---:|---:|---:|---:|
| 15, pause | 65.0 | 21.62 | 54.45 | 2.62 |
| 19, pause | 73.8 | 17.37 | 48.03 | 2.51 |
| 23, pause | 52.5 | 18.31 | 81.18 | 3.17 |
| 23, UMWAIT | 60.6 | 17.24 | 55.89 | 2.77 |

The pool took 36.9 µs per distinct CPU expert job at 19 workers and
37.4 µs at 23 workers with pause. Meanwhile, the verifier's per-layer
host interval grew from 19.71 to 34.03 ms/window. The staging counter
overlaps that host interval when the first step gathers PLE rows.
The static-slice path bypasses the per-task probe, which explains the
zero task and dependency counters in these reports. The timings
locate the regression in the host path outside the expert pool.

Two later 19-worker runs encountered Linux order-0 page allocation
failures near full restores of 192K–213K-token sessions. The engine
held 29.28 GiB of page-locked expert weights, and the conversation
cache reached 21.7 GiB before the second stall. Its configured RAM
budget was 32 GiB on a host with 62.16 GiB usable. In the second stall,
the Normal zone fell below 20 MiB free against a 64.9 MiB minimum.
The compressed swap allocator grew from 7.9 to 22.5 GiB under pressure.

The v2/v3 parked reader now checks physical RAM for the decoded image
as well as the streaming workspace, for full and prefix restores. The
server can release idle buffers and evict unused snapshots before the
read. The headless profile uses one parked slot with an 8 GiB RAM limit.
The SSD archive still holds saved sessions. The active context limit is
262,144 tokens.

On 2026-12-05, the RTX 3080 12 GB and Core Ultra 7 270K Plus completed all
six headless arms using the same 2,240 GPU expert slots and fixed 0.35
PCIe share. Each decode generated 768 tokens. There were zero expert
reads from storage and zero measured swap growth. The lowest sampled
`MemAvailable` was 19,029 MiB. The prompts in this run reached 8,306
tokens. Long-session restores were outside this run.

| Workers, all with pause | Decode (tok/s) | CPU pool (µs/expert job) | Neural width-4 p95 (ms) | Neural width-4 p99 (ms) | CPU package joules/token |
|---|---:|---:|---:|---:|---:|
| 19 | 72.1 | 36.42 | 49.06 | 50.90 | 2.80 |
| 20 | 73.8 | 34.63 | 47.84 | 49.77 | 2.82 |
| 21 | 74.6 | 33.23 | 47.64 | 48.98 | 2.83 |
| 22 | 73.7 | 32.12 | 48.60 | 50.55 | 2.90 |

The 19-, 20- and 21-worker outputs matched. At 21 workers the expert
pool was about 9% faster per job than at 19. At 22, the pool took less
time again, but width-4 tail latency rose and the average number of
tokens per window fell from 2.83 to 2.80. The headless production profile
uses 21 workers, automatic expert placement and PCIe share. The measured
throughput applies to the fixed-budget run. `STRATA_POOL_UMWAIT=0`
selects `PAUSE` for short waits, with sleep after 20 ms idle.

The first direct PLE run had higher storage latency. Its PLE blocked
time on the 611-token prompt was 2.30 s, versus 0.14–0.15 s in the
later direct worker runs. Those runs took 1.83 s and 6.83–6.88 s on the
611- and 8,306-token prompts respectively. The 19-worker mmap arm took
1.79 s and 6.76 s, with 72.1 tok/s decode, matching 19-worker direct
decode throughput to the reported precision.

The 19-worker CPU-share arm took 1.06 s and 6.41 s on those prompts.
It uses pinned activation and output buffers so the CPU can compute
some experts while the GPU handles the rest. Its decode reached 70.8
tok/s with a different output and 494 of 626 drafts accepted, versus
496 of 607 in the 19-worker baseline. The decode comparison includes
a routing and acceptance change. The production profile uses CPU share
`auto` and direct PLE reads. The 21-worker CPU-share combination is a
deployment choice. The two parameters were measured separately.

One 211,801-token prompt reused 211,786 tokens and generated 1,006.
The request read no experts from storage. It read 2,800 MiB of KV from
host RAM, with 93.50% of KV block reads hitting VRAM. With
`STRATA_LOOP_STEP_TIMING=1` and `STRATA_LOOP_KV_TIMING=1`, each QSA
step in a single-GPU Looped verifier reports `kv_resolve` in ms/window.
It measures page lookup and host-to-device copy together on the GPU
timeline. This portion is included in `qsa`. Replay a long-context
request and compare copies and total window time before changing the
split of VRAM between KV and experts.

## Credits

- Adapter integration from [alesha-pro/Strata](https://github.com/alesha-pro/Strata/tree/feat/looped-qwen4exp).
- Recurrent core architecture inspired by [`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen) (MIT).
- Engine based on [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (MIT).
