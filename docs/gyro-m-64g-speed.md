# Gyro-M speed profile on 64 GB and Ampere

The profile was first measured on the 0.1.69 engine and uses Qwen3.8 Flash Next Gyro-M
TQ2_0-noPLE with the separate BF16 PLE table. It keeps the 262,144-token
context limit, k8v4 cache, DFlash2, expert-cache warm-up, and a route prior of
zero. One 12 GB Ampere GPU holds the hot experts. System RAM holds the
remaining experts, which can be read directly from the mapped GGUF with
`--mmap-experts --resident-experts`. This engine requires a valid static
expert ranking to establish the GPU and CPU placements. A ranking from
the same geometry can seed a new model and be replaced by that model's
routing observations. A route prior of zero lets the model route without
bias from the ranking. The model's 48 layers use TQ2_T for
gate, up, and down. An index and dense pack made from the same shard are
sufficient. A packed duplicate of the expert weights would use another
29.9 GiB of disk.

The old 32 GB profile mapped temporary conversation K/V to files and
dropped its resident pages after each park or restore. Parking now uses
ordinary RAM segments and the segment pool. A spill read that temporarily
lacks RAM or hits an I/O error keeps the entry available for another request.
The durable V2/V3 archive, bounded asynchronous generation commits, and the
tool and repetition protections remain in place. The archive is kept in a
separate namespace for Gyro-M.

## Headless comparison

The benchmark entry runs before the public API is bound. It measures one
baseline and five variants with the same model, prompts, expert profile
seed, and context settings. The backend is loopback-only during trials.
The daily profile is used once the comparison ends.

| Variant | What the comparison measures |
| --- | --- |
| BF16 PLE mmap | Whether the kernel's file cache lowers PLE time on long prompts or repeated prefixes. The table is 95.4 GiB and cannot fit entirely in RAM. |
| TQ2_T row chunks 8 | Whether sharing a codebook load across more expert rows on SM86 saves enough overhead to offset reduced block parallelism. The baseline launches the existing subwarp kernel with four row chunks. |
| TQ2_T AVX2 | Disable only the AVX-VNNI dot path to measure its end-to-end effect on this CPU. |
| CPU prefill auto | Whether grouped prompt work on the CPU improves fresh prefill when the experts can remain resident. The engine applies its normal capability checks. |
| MTP | Whether its draft acceptance and latency beat DFlash2 on this model, including their effect on VRAM and expert coverage. |

The report records first-content latency, prefill and decode timings,
streaming gap percentiles, window times by shape, draft acceptance, PLE
time, RAM and swap, expert cache hits, and expert file reads. Baseline
vision uses a generated image to check that the text model can release
and recover VRAM. Use the model's normal output length and verify zero
expert file reads before comparing decode speed.

## CPU expert dot measurements

An initial microbenchmark used 64 real Gyro-M expert blobs from layer 0
(79.7 MiB) and deterministic synthetic activations on an Intel Core Ultra 7
270K Plus. Seven interleaved AVX2 and AVX-VNNI pairs measured the sum of
the gate, up, and down projections. At widths 1 through 8 these projections
gave bitwise equal results to the existing AVX2 and scalar kernels.

| CPU core | One token | Three tokens | Eight tokens |
| --- | ---: | ---: | ---: |
| P core | -3.6% | -3.7% | -9.6% |
| E core | -4.0% | -11.2% | -9.5% |

The percentages are changes in CPU kernel time. `VPDPWSSD` fuses the
second pairwise dot and add in each 32-weight group. The integer reduction
and floating-point order are preserved. The engine selects this path only
for TQ2_T on a supported AVX2 CPU with AVX-VNNI. `STRATA_TQ_AVXVNNI=0`
restores the existing AVX2 rows. Other AVX2 trellis formats retain their
present kernels.

## Desktop results

Tested December 3, 2026 on Linux/KDE, with an RTX 3080 12 GB, a Core Ultra 7
270K Plus, and 64 GB installed RAM. The engine used k8v4, a configured 256K
context limit, 512 MiB VRAM reserve, and the same expert-profile seed for
all four arms. Generation was greedy, with maxima of 1,536, 768, and 384
output tokens. The cold prompt had 29,174 tokens, and the following prompt
reused 29,154 tokens. The 256K limit was not stress-tested.

| Desktop arm | Short decode (tok/s) | Cold 29K decode (tok/s) | Reused 29K decode (tok/s) | Cold 29K first content (s) | Reused 29K first content (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| DFlash2, PLE mmap | 79.6 | 53.1 | 46.4 | 12.26 | 0.37 |
| MTP, PLE mmap | 79.2 | 54.6 | 88.9 | 12.13 | 0.81 |
| DFlash2, PLE direct | 85.2 | 60.7 | 98.6 | 12.08 | 0.27 |
| DFlash2, PLE mmap, AVX2 without VNNI | 79.3 | 57.7 | 60.5 | 12.26 | 0.29 |

All requests completed and reported zero expert reads from the model file.
DFlash2 page-locked 28.24 GiB of CPU experts and cached 3,176 GPU experts.
MTP cached 2,973 GPU experts. The short run with PLE mmap illustrates why
MTP's higher yield of 3.44 versus 2.97 tokens/window did not improve
throughput. Each MTP window took 43.37 ms instead of 37.32 ms, and the CPU
expert component rose from 14.71 to 19.80 ms. On DFlash2, full target
verification took 35.89 ms, while the drafter took 1.33 ms.

This was one pass per arm. Output hashes differed across several
comparisons, and desktop scheduling and filesystem cache state were
uncontrolled. The MTP and direct DFlash2 reused-prefix outputs did match.
The 12.08–12.26 s range for cold first content does not establish an I/O
speedup. The CPU microbenchmark isolates the TQ2_T kernel improvement,
while this pass does not establish a consistent end-to-end improvement
from AVX-VNNI. KDE stayed active. While desktop zram usage grew during
loading, the on-disk swapfile showed no use during the follow-up check.
The baseline also passed cold and cached image checks, including returning
the GPU experts after the cold picture.

## QSA history probe

`STRATA_QSA_HISTORY_PROBE=1` enables a diagnostic for single-GPU CUDA
DFlash2 serving. It copies the verifier's logical QSA cell IDs into pinned
host memory and reads them after the verifier's existing stream wait.
The report contains aggregate counts. It uses no extra
per-layer synchronization and writes no token IDs or prompt text. Leave
it off for normal latency measurements.

For every committed draft row, across all QSA layers, the probe counts
the positions selected by that row which had already been committed when
drafting started. It compares those positions with the QSA selection of
the previous window's last committed row in the same layer. The anchor,
future rows and rejected proposals do not count. Neural and prompt
lookup proposals are reported separately. The first window of each
request seeds the comparison. Nonconsecutive windows do not contribute.
Positions at or before `anchor - draft_window` are counted as older than
the drafter's recent context. This is a conservative boundary for later
draft depths, whose sliding windows can exclude more positions.

The probe measures selection coverage. It does not measure the fraction
of attention weight on those cells or the acceptance gain of a draft
that can read them. Reusing the positions also requires a compatible K/V
representation for the drafter.

### Desktop probe results

The December 3, 2026 comparison on the same RTX 3080 tracked all 12 QSA
layers. Both arms used the same expert profile and froze expert
swaps. Two synthetic long prompts produced the same output hashes
with the probe off and on. The short control produced no history
samples. Its output hashes differed and the two starts chose
different automatic PCIe shares during that request.

| Input tokens | Accepted DFlash2 rows compared | History more than 2048 positions away | Previous selection's coverage of that older history |
| ---: | ---: | ---: | ---: |
| 29,174 | 194 | 84.9% | 55.4% |
| 77,556 | 182 | 87.5% | 38.4% |

Each acceptance row contributes one comparison per layer. Both long
runs reported zero expert reads from disk. There were no accepted
lookup proposals to compare in either long request. The older history
counts show that a recent-only draft window misses many cells the
target selects. A single previous selection leaves 45–62% of those
older cells uncovered on these prompts. A test of two or more recent
selections under the same candidate budget could determine whether
that gap is recoverable before changing the drafter.

## DFlash2 confidence on desktop

On December 3, 2026 the RTX 3080 desktop ran the same DFlash2 engine,
expert profile, fixed PCIe fraction 0.35, and three measured prompts at
draft confidence 0.80 and 0.65. Expert swaps were off for both arms.
Each cold run read 29,174 prompt tokens. Each warm continuation reused
29,154 tokens, and all requests made zero expert reads from the GGUF
during decode.

| Workload | Output tokens | Drafts accepted per window, 0.80 to 0.65 | Verify windows, 0.80 to 0.65 | Decode rate (tok/s), 0.80 to 0.65 | Stream gap p95 (ms), 0.80 to 0.65 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short prompt, long coding output | 1,536 | 1.943 to 2.193 | 522 to 481 | 62.3 to 63.3 | 58.5 to 58.9 |
| Cold 29K report | 768 | 0.887 to 1.093 | 407 to 367 | 52.7 to 54.1 | 54.5 to 55.1 |
| Reused 29K prefix | 384 | 0.864 to 2.879 | 206 to 99 | 52.2 to 69.6 | 55.1 to 60.4 |

For the cold report, the looser gate sent 463 drafts instead of 408.
It accepted 401 instead of 361 and cut single-row neural windows from
185 to 124. The acceptance fraction went from 88.5% to 86.6%, and
accepted drafts per window rose by 23%. The mean verify window became
more expensive (34.45 to 37.28 ms), while the lower window count
improved decode throughput. First-content latency was roughly 12 s
cold and 0.25 s after prefix reuse at both settings.

The main output hashes differed across arms. This was a one-pass desktop
comparison with a fixed PCIe share and a static GPU expert cache. The large
change on the warm continuation needs reproduction before treating it as
a general gain. The user's desktop service was restored at 0.80 after
the comparison.

### Confidence sweep with adaptive experts enabled

A second desktop comparison on December 3, 2026 kept
`STRATA_ADAPT_FETCH=2` active. Both batches used the same engine SHA,
expert profile SHA, 0.35 PCIe fraction, DFlash2, BF16 PLE direct I/O,
and four workloads. Coding produced 1,024 tokens, cold report 512,
warm continuation 384, and analysis 640. The cold report read 29,174
tokens and the warm continuation reused 29,154. The reported decode
expert file reads were zero throughout.

The 0.55 and 0.80 first-pass runs had concurrent KDE Baloo disk
activity and high PLE wait. The 0.55 coding case spent 7.26 s blocked
on PLE in that run and 0.26 s in the repeat. The 0.80 coding case spent
8.52 s blocked initially and 0.32 s in the repeat. The table uses the
quiet repeats for those thresholds and adds 0.60 from that batch. Baloo
was resumed after the tests.

| Draft confidence | Coding tok/s | Cold 29K tok/s | Reused 29K tok/s | Analysis tok/s | Four-workload geometric gain over 0.80 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.45 | 89.6 | 63.2 | 67.5 | 66.7 | +4.56% |
| 0.55 | 91.9 | 63.7 | 65.3 | 65.0 | +3.96% |
| 0.60 | 93.0 | 62.8 | 70.4 | 63.1 | +5.00% |
| 0.65 | 88.4 | 65.3 | 19 output tokens | 63.0 | — |
| 0.72 | 91.1 | 61.8 | 70.3 | 63.4 | +4.15% |
| 0.80 | 89.2 | 58.6 | 66.3 | 61.5 | Reference |

0.60 improved all four decode rates over 0.80. Its stream-gap p95 was
within 0.7 ms of 0.80 on all four. In the cold case, 0.60 raised the
accepted drafts per window from 0.842 to 1.188 and reduced verify
windows from 278 to 234. Verify time per window rose from 30.01 ms to
33.39 ms. Fewer windows outweighed the cost of each wider window.

The main completion hashes differed across settings. 0.65 ended its
warm continuation naturally after 19 tokens, so its throughput on
that request does not enter the four-workload score. The equal-weight
score makes 0.60 the best observed general setting, with 0.45 only
0.44 percentage points behind it. Real traffic with different prompt
mixes can rank the close candidates differently. The desktop service
was restored at 0.80.

## CPU, GPU, and PCIe waits on desktop

The December 3, 2026 probe used the desktop Gyro-M engine on the RTX 3080
12 GB and Core Ultra 7 270K Plus with 64 GB DDR5. It kept DFlash2
confidence at 0.60, BF16 PLE direct I/O, and adaptive expert fetch at 2.
The first three runs used the same expert profile and fixed the PCIe
share at 0.35. The desktop engine starts at 0.20 and previously settled
at 0.35 during a request. All three workloads hit their generation cap,
and none read expert weights from disk during the measured decode.

| Workload | Generated tokens | 15 workers (tok/s) | 15 workers with GPU stamps (tok/s) | 8 workers (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Short coding prompt | 1,024 | 93.7 | 90.7 | 79.7 |
| After reading a cold 29,174-token prompt | 512 | 64.8 | 62.8 | 57.3 |
| After reusing 29,152 prompt tokens | 512 | 88.5 | 85.6 | 72.4 |

The normal runs used `STRATA_DECODE_TIMING=1`. GPU stamps used
`STRATA_VERIFY_PROFILE=1`, which disables some fused and overlapped paths.
Each arm ran once and outputs varied. The short run with GPU stamps and
the eight-worker short run produced the same output. The table below
shows milliseconds per target verification window. CPU and GPU timings
are recorded from different sides of overlapping work.

| Stage | Short | Cold 29K | Warm 29K |
| --- | ---: | ---: | ---: |
| Full window, normal | 33.95 | 32.94 | 41.34 |
| Host waiting for GPU routing, normal | 9.91 | 9.70 | 10.48 |
| CPU expert pool, normal | 16.33 | 13.55 | 22.78 |
| CPU expert pool, eight workers | 22.08 | 19.83 | 30.50 |
| GPU waiting for the host plan, including reading it | 1.18 | 1.78 | 1.48 |
| GPU waiting for flag B and fetching PCIe expert blobs | 8.22 | 6.97 | 11.92 |
| GPU waiting for CPU expert results, including PLE at layer zero | 4.54 | 4.87 | 5.84 |
| GPU computing VRAM-resident expert groups | 3.38 | 2.57 | 3.34 |
| DFlash2 draft, normal | 1.37 | 1.36 | 1.42 |

The PCIe probe at engine startup measured 25.3 GB/s host to device.
The GPU-stamped requests fetched an average of 3.23, 2.66, and 4.75
distinct experts per layer per window. With 48 layers and 1,305,600 bytes
per expert, this corresponds to 202, 167, and 298 MB per window. Dividing
these estimates by the combined flag-B-and-fetch time gives roughly
24–25 GB/s. One-second NVML samples in the normal decode had median
PCIe receive rates of 5.6–8.2 GB/s. The short transfers between layers
and the rest of each window account for the difference in timescales.
NVML reported 26–31% median device-memory activity in normal decode.
This is the share of the sample interval with memory activity. DDR and
GPU DRAM byte counters required profiling permissions unavailable to
this run.

A follow-up enabled the normal automatic PCIe setting. It started at
0.20 and chose 0.35 in the warm-up. An extra GPU stamp after flag B
split the handoff wait from the kernel that fetches weights and rebases
their pointers. The follow-up used the saved desktop expert profile
available at that point. Compare times within a column. Its outputs
and routing can differ from those in the fixed-share runs.

| GPU stage, ms per window | Short | Cold 29K | Warm 29K |
| --- | ---: | ---: | ---: |
| Wait for flag B alone | 0.16 | 0.16 | 0.16 |
| Fetch weights over PCIe and rebase pointers | 7.99 | 7.21 | 13.23 |
| GPU computes the fetched experts | 1.46 | 1.38 | 1.97 |
| GPU still waiting for CPU results after its expert work | 5.23 | 4.91 | 6.09 |

The measured transfer stage moved an estimated 200, 176, and 330 MB
per window, or 24.4–25.0 GB/s. This is close to the pinned H2D probe
rate. The extra stamp shows that weight transfer accounts for almost all
of the original `waitB` column. The CPU expert pool remains a separate
limit, since its results are still needed after the GPU's own work.

A separate CPU test pinned workers to physical cores and called the
production TQ2_T gate, up, and down kernels with real expert weights and
synthetic activations. Five interleaved pairs compared a fixed weight
blob per worker with a 334 MB stream of 256 blobs. With 15 workers and
one token per expert, weight-equivalent throughput was 41.9 GB/s cold
and 42.4 GB/s hot. With two tokens it was 36.5 and 36.7 GB/s. The
read-only sequential control reached 100.6 GB/s. The hot placement
improved the expert runs by about 1%. Together with the worker-count
comparison, this points to CPU expert computation as the larger part of
the CPU-side limit. The equivalent rates count expert blob bytes per
completed job. They are separate from measured DRAM traffic.

Cold first content took 12.04 s normally and 12.19 s with eight workers.
The 29,149-token GPU prefill trace covered 11.58 s. Expert gate/up GEMM
took 3.42 s, QSA attention 1.86 s, and waiting for prefill copies 1.00 s.
The 29K reused prefix produced its first content in 0.52 s normally.
Long cold prefill is primarily GPU work. Decode alternates between GPU
routing, CPU expert work, and per-layer PCIe transfers.

## Expert scheduling and cache replay

The December 3 desktop follow-up used the same Gyro-M model, saved expert
profile and 0.60 DFlash2 gate across the 0.1.69 arms. Every request reached
its output cap of 1,024 tokens for short code and 512 for the two document
cases. The host thread already ran on a P core on all arms. The startup
PCIe probe measured 25.3–25.4 GB/s. The automatic share settled at 0.35
with 15 workers and 0.30 with 18 or 20.

| Arm | Short code tok/s | Cold 29K tok/s | Reused 29K tok/s | CPU time per distinct expert (μs, across workloads) |
| --- | ---: | ---: | ---: | ---: |
| 15 workers | 89.8 | 60.8 | 87.4 | 46–47 |
| 18 workers | 93.2 | 66.2 | 79.5 | 39 |
| 20 workers | 67.0 | 67.9 | 97.0 | 35–36 |
| 15 workers, `STRATA_PCIE_BALANCE=1` | 83.2 | 62.7 | 85.1 | 46–47 |

`STRATA_PCIE_BALANCE=1` reduced the short code's CPU expert phase from
15.77 to 10.12 ms per verify window. It raised the PCIe expert count from
3.09 to 5.38 per layer per window and the host's wait for GPU routing
from 9.84 to 17.96 ms. The window was slower overall.

The 20-worker short run recorded 4.69 seconds blocked on BF16 PLE reads,
against 0.56 seconds in the 15-worker run. The CPU expert phase improved
even in that run. The 18-worker warm-prefix run also shows the effect of
different generation paths. It had a shorter verify window (34.24 vs
42.76 ms) and fewer output tokens per window (2.72 vs 3.74). These are
single-pass comparisons with the real automatic PCIe share and PLE I/O.

The same synthetic inputs fed a separate routing trace. The offline
replay held the initial 3,050 cache slots and 762 pinned slots fixed.
It counted distinct experts, the H2D fetches and the D2H evictions. The
simulated baseline undercounted measured distinct misses by 5–11%, so
policy deltas are screening estimates. A faster decay (0.50), more eager
admission, and counting an expert only once per window gave no consistent
improvement. A slower decay (0.85) reduced estimated eviction bytes by
23–37%. Fetch traffic rose about 1% on short and cold requests and fell
about 1% on the reused prefix. The replay tool uses engine request logs
to align timed windows in the trace. It publishes aggregate counts only.

## Upstream 0.2.24 and the 64 GB profile

The upstream `v0.2.24` tag includes Qwen 0.1.72 for Linux. An isolated
merge kept the local archive, tool boundary, repetition recovery,
resident adaptive fetch, vision lease and TQ2_T AVX-VNNI changes. The
release's GGUF stage-pool fix applies to the model's mapped file tier.
The new CPU four-row default is reached after the TQ2_T trellis dispatch
has already returned. This quant therefore keeps its existing CPU path.
Upstream's published Qwen speed comparison used IQ3_S, MTP and an
RTX A6000.

| Arm | Short code tok/s | Cold 29K tok/s | Reused 29K tok/s |
| --- | ---: | ---: | ---: |
| 0.1.69, 15 workers, decay 0.70 | 89.8 | 60.8 | 87.4 |
| 0.1.72, 15 workers, decay 0.70 | 87.8 | 63.7 | 88.7 |
| 0.1.72, repeat of the fused-TQ default | 91.3 | 65.0 | 89.7 |
| 0.1.72, 20 workers, decay 0.70 | 84.9 | 57.6 | 83.2 |
| 0.1.72, 15 workers, decay 0.85 | 96.6 | 70.6 | 92.2 |

The version alone gave similar speed. Fused TQ was already set in the
desktop launcher, so the explicit fused arm repeated the normal path.
The 20-worker run measured 18.4 GB/s of CPU expert work in warm-up. Auto
PCIe moved the share to 0.55 instead of the 0.30 seen with 20 workers
on the previous engine. The GPU then fetched 5.40 experts per layer
per window on code and 8.07 on the reused prefix. This variation in
the automatic split limits what the comparison says about worker count.
The first 0.85 run was faster on all three workloads, with fewer PLE
waits. In the code, cold and reused cases, the engine's resident exchange
counter rose by 12.31, 19.39 and 14.03 exchanges per window, instead of
25.03, 39.50 and 30.93. The number of PCIe experts fetched to run the
current layer stayed similar. The change reduced residency churn.

The earlier 32 GB setup disabled CPU prefill sharing after a RAM
admission problem. The 64 GB profile already removed its disk-backed
temporary conversation buffers, resident quota and partial pinning
overrides. Its hot expert pool remains in RAM during decode. The BF16
PLE table still makes independent SSD reads. The `PLE_COPY_STREAM`
switch's specialized upload applies to raw IQ4_NL PLE rows. The
reduced group scratch is an MMQ-only option and defaults to disabled.

The follow-up used 768 output tokens for code, a fresh 1,573-token
prompt, the same cold 29K prompt, and a reused 29K prefix. It used the
same expert seed and tested each changed setting by itself.

| 0.1.72 arm | Short code tok/s | Cold 29K tok/s | Reused 29K tok/s | First content at 1,573 tokens (s) | Cold prefill GPU timeline (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 15 workers, decay 0.70 | 89.5 | 60.9 | 88.1 | 1.659 | 11.355 |
| Decay 0.85 | 95.6 | 71.2 | 92.6 | 1.621 | 11.397 |
| Upstream CPU prefill sharing | 93.1 | 70.0 | 89.2 | 1.519 | 11.408 |
| 128-row fused prefill tile | 91.8 | 63.8 | 77.1 | 1.636 | 11.360 |

Restoring the upstream CPU prefill default enabled sharing for chunks
up to 2,048 tokens. The 1,566-token GPU trace inside the shorter request
fell from 1.493 to 1.350 seconds. The 29K prompt still primarily uses the
GPU. Forcing the 128-row tile left the long prompt timeline flat and
raised gate/up time from 3.391 to 3.447 seconds. Keep the current tile
selection rule for this profile.

The selected desktop profile uses 0.1.72, 15 CPU workers, decay 0.85,
automatic PCIe partitioning, and the upstream CPU prefill share.
It drops the explicit zero overrides for group scratch, PLE's separate
upload stream, and CPU prefill sharing. DFlash2 stays at 0.60 with
route prior and tail skip both at zero. The version and policy arms
measured these settings separately.
