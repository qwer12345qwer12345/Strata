# Signal 2 headless follow-up

The first Signal 2 boot used engine 0.1.69, CUDA SM86, RTX 3080 12 GB, the BF16 table, a frozen expert profile and route prior 0.5. Each trial started with 4,706 GPU expert slots and a 21.62 GiB page-locked RAM complement.

| Arm | Long-code decode | GPU expert hits | Streaming p99 | 29K cold first content |
| --- | ---: | ---: | ---: | ---: |
| Production baseline | 138.5 tok/s | 92.5% | 30.36 ms | 11.09 s |
| Single-row Q8 off | 135.3 tok/s | 92.2% | 30.87 ms | 11.20 s |

Both long-code samples generated 1,536 tokens and reported zero expert file reads. The Q8-off arm completed, while the baseline stopped when available host RAM fell to 1,020 MiB at the 1,024 MiB guard. Four-row neural window p95 was 29.03 ms on baseline and 28.11 ms with Q8 off. The matched timings point in different directions, so the existing Q8 default stays and this arm leaves the next boot. The mid-coverage adaptation-off arm stopped during decode with a generic streamed error. Its original native error is unknown because the trial log was more temporary than its JSON report.

## DFlash2

The production engine reported `dflash2: draft rows out of range` at 18:28:47 and restarted. The eight-row drafter rejects its input before allocating or launching a graph when `n_new > 8`. The suffix verifier supports up to 16 rows and the commit-to-draft path passed those committed taps straight to the eight-row entry point. Some 16-row verifier windows complete without incident when they commit at most eight. Logged pre-capture VRAM reached 148 MiB, and the driver log had no CUDA allocation or GPU fault at this failure.

[Upstream PR #7015](https://github.com/Niko1221/Strata/pull/7015) uses a synchronous bridge. It commits the prefix in narrow batches, copies the last row to a fixed landing buffer and runs the regular graph on that row. The new candidate captures the same context batches and the eight-row block on the original verifier buffer. Each attention layer waits for the final context chunk's K/V signal. The host waits at draft completion. Context-only updates also support 16 committed rows, including the idle DFlash2 drafter when auto mode selects MTP.

The candidate reuses the current SM86 shape kernels, K/V buffers and context scratch. It reserves eight extra position entries and 22.5 KiB of pinned host staging for the ring log. CUDA Graphs for widths above eight are created on first use. A wide graph allocation failure switches that width to the same kernels queued without a graph. The model keeps its eight-row block and the target verifier still checks every proposed token.

Sixteen-row verification is expensive for a short acceptance streak. In the earlier Signal 2 baseline one 16-row suffix window took 68.6 ms and accepted one draft. Four-row neural windows had a median of 24.0 ms. The next run tests upstream `STRATA_DF2_LOOKUP_SKIP=8` for long suffix matches. The existing draft policy still decides whether to use the suffix. When it does, the engine updates the DFlash2 ring and skips a neural draft. Trace timing includes deferred context and fallback drafting work. The report counts both outcomes by request.

## Save latency and host memory

Nine production auto-saves took 30.0 seconds each and returned HTTP 503. A full save sampled 1,394–1,824 MiB available and needed approximately 1,891–1,893 MiB, including the 1,536 MiB RAM floor. The gateway's synchronous save kept the conversation lock while the backend polled for memory. The session directory had no completed archive. Some long requests also spent a separate 30–37 seconds blocked on PLE reads; that is prompt work and independent of the 30-second save retry.

The follow-up allows an automatic save to attempt native cache reclamation once and return a typed RAM refusal immediately if it still cannot admit the write. Explicit session saves retain the existing settling behavior. A refusal keeps any prior archive. This bounds the observed blocking wait. A successful archive still needs sufficient RAM.

The tentative memory arm limits context to 221,184 tokens and halves the BF16 PLE row cache to 524,288 entries. The production 262,144-token configuration allocated 2.39 GiB of pinned host K/V beyond the 20,480 GPU-resident cells. Reducing the reserved range and halving the PLE row cache could recover about half a GiB. The benchmark records save return status, timing, RAM and bytes written on an isolated temporary archive. The production context and PLE settings are untouched.

## Second headless run and production promotion

The real Q4 pack passed draft-token, probability and K/V ring parity across every width from 9 to 16, plus narrow rounds, ring wrap, graph invalidation and context-only updates. In 24 warm pairs at width 16, draft p50 fell from 1.103 to 1.063 ms and p95 fell from 1.320 to 1.080 ms. These timings cover the drafter and its context update. They do not include target verification.

After the trials, the original production engine served a 93,471-token prompt. It exited twice after a 16-row verifier window with `dflash2: draft rows out of range`. The verifier reported 202 MiB free before capture and the kernel log had no GPU fault or OOM event. The gateway started a fresh engine on the next request each time. The same checksum that passed the Q4 check is now installed in the normal boot path with the 16-row limit and prior 0.5. The attempted benchmark fingerprint was carried forward because all six arms already ran on that checksum.

| Arm | Min available RAM | Added swap | Long decode | Expert file reads | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| Baseline, prior 0.5 | 1,023 MiB | 0 MiB | 131.6 tok/s | 0 | Memory guard stopped the suite before the rewrite and archive probe |
| Lookup skip 8 | 965 MiB | 157 MiB | 129.3 tok/s | 0 | Memory guard |
| Mid-coverage adaptation off | 1,245 MiB | 13 MiB | 121.8 tok/s | 0 | Complete |
| Prior 0.25 | 1,166 MiB | 4 MiB | 126.8 tok/s | 0 | Complete |
| Prior 0 | 1,133 MiB | 3 MiB | 110.5 tok/s | 0 | Complete |
| Context 221,184 and PLE row cache 524,288 | 1,726 MiB | 2 MiB | 130.9 tok/s | 0 | Complete |

The harness stops below 1,024 MiB of available RAM or above 512 MiB of additional swap. The earlier engine exit and this harness stop are independent observations. The `lookup-skip=8` arm skipped three drafts and ran 22 deferred drafts on the long-code case. It skipped none and ran 98 deferred drafts in the rewrite. The baseline never reached the rewrite. Default lookup deferral stays off, and the measured prior 0.5 remains the production setting.

The memory arm has evidence for both sustained decoding and a successful save. It wrote 571,223,919 bytes in 650.8 ms at 1,735 MiB available. The old 262,144-token profile reserves 2.39 GiB of pinned host KV in addition to 21.62 GiB of page-locked experts. The smaller context alone removes about 415 MiB of that KV reservation. The full arm raised observed minimum available RAM by 703 MiB. Its 29K prompt prefill rose from 11.14 to 11.33 seconds. The two changes were tested together, and larger prompts may have a different PLE cache hit rate.

The production context stays at 262,144 tokens. Automatic saves use the bounded admission path that can return a typed RAM refusal promptly while keeping the previous archive. The verified 221,184-token profile is the option when reliable saving under pressure matters more than the extra 40,960 tokens. Keeping more RAM free by putting experts on SSD would change the zero-file-read result. The post-promotion production request remains to be checked after the next headless boot. The desktop GPU was occupied at installation.

## Bounded archive memory at 256K context

The old full-save admission estimated 355–357 MiB of additional host RAM. It counted two copies of the selected checkpoint and one capture of live state. The checkpoint was about 113 MiB in the observed failing saves. Incremental planning also made its first fresh-checkpoint copy before RAM admission.

The synchronous writer now borrows validated checkpoints for the duration of the session lock. Full and incremental archives stream those fields without cloning them. The admission estimate retains the live-state capture, the K/V source directory and the write buffer. The two eliminated copies account for about 225 MiB at the measured geometry. Roughly 130 MiB remains in the write-side estimate. These are buffer-accounting estimates. Host high-water marks and save latency at 256K still need a model run.

V2/V3 size passes now sum K/V extents without reading the underlying bytes. The actual write reads them directly into the output block. V3 had two size passes before a full segment write, so the change removes two reads of the same K/V. Streaming readers keep one field reader alive at a time and hash each block in its original read buffer. Optional read-ahead buffers are included in the full-read RAM estimate. The disk layout and checksum rules stay compatible with existing archives.

The archive file tests passed 375 checks with serial reading and 375 with read-ahead depth four. They compare V1/V2 write bytes, test V2/V3 checkpoint rotation and restore, and assert that a V3 full write reads exactly the K/V payload once. The memory tests passed 121 reclaim checks and 45 admission checks. The startup framework passed eight tests and a dry run proving that ordinary comparisons use the resolved production executable, server source and cache capacity.

A full headless validation needs a save and a subsequent disk restore after reaching the 262,144-token capacity. Record the archive bytes, peak available RAM, native capture and write times, and reread tokens, with zero expert file reads and the same resolved profile. The running profile and its RAM floor stay at the previous production settings until that validation. The write budget and the remaining reserve for the OS are independent quantities.

## SSD spill exhaustion and model disconnect

A subsequent production boot completed 313 requests and processed a prompt of 196,392 tokens. The previous DFlash2 row-limit error did not recur. About 49 minutes into this boot, V3 saves began refusing new generations for lack of disk space. The gateway then logged native process exit code -7 (SIGBUS) and stopped relaunching it after three failures in ten minutes. The kernel log showed no OOM kill or NVIDIA Xid during that boot. No crash stack was available, so the exact SIGBUS instruction is unconfirmed.

Temporary SSD spill consumed about 121 GiB in 117 V3 directories even though its nominal budget was 32 GiB. V3 snapshots are directory trees. The spill tier used a single-entry unlink and released its accounting when the nonempty directory remained. The restart path also checked free space before reaping the crashed process's temporary namespace, so subsequent starts on the full disk left it behind. Removing the one unlocked temporary namespace raised available space from 3.7 GiB to about 125 GiB. Five committed V3 archives were retained and passed read-only structural verification.

Temporary spill now uses a single file (V2 when enabled); formal L2 archives retain V3 incremental generations. Eviction removes both files and legacy directory trees, releases the budget only after removal and leaves in-flight reads charged until their file goes away. Startup reaps dead temporary namespaces before measuring disk capacity, and each spill write checks the configured free-space floor. Linux disk-backed park buffers now reserve disk blocks before touching the mapping. Refusal falls back to the existing anonymous allocation path. A sparse mapping running out of disk blocks was one possible source of SIGBUS and has not been proven as the original crash site.

Six cache tests passed, including spill operation with V3 enabled, legacy directory removal, disk reserve refusal, and preservation of a durable archive. V2/V3 read-ahead passed 375 checks. A Btrfs allocation smoke test passed and an injected ENOSPC verified that the anonymous fallback retained the written bytes. The SM86 build is installed at the headless boot path. Prior remains 0.5 and the context ceiling remains 262,144 tokens. The desktop session was left running; headless 256K save and restore validation is pending.

## Prior comparison setup

For the November 27 run, production and the headless baseline used route prior 0.25. The host setting lives in `$XDG_CONFIG_HOME/strata/headless.json` (or `~/.config/strata/headless.json`) and takes effect after GRUB selects a model profile, before either the tests or the server start.

The benchmark records minimum available RAM and maximum added swap without interrupting any arm at a memory threshold. The time limits and native session admission rules stay the same. In a simulated trial at 256 MiB available and 1 GiB added swap, the timed request still completed and both figures reached the report. This verified the harness policy before the actual headless run.

## November 27 headless results and November 28 configuration

The baseline and three trial arms finished on the same SM86 engine and frozen expert profile. The 0.25 baseline logged 610 MiB minimum available RAM and 1,317 MiB of added swap and still completed. The 0.5 trial observed 1,131 MiB and 24 MiB respectively. The overall memory measurements came from separate sequential starts and do not establish that changing the router frees RAM.

| Route prior | Code decode, 1,536 tokens | 29K cold decode, 768 tokens | 29K warm prefix decode | Code VRAM expert hit rate |
| --- | ---: | ---: | ---: | ---: |
| 0.25 (baseline) | 123.3 tok/s | 77.4 tok/s | 142.9 tok/s (384 tokens) | 89.5% |
| 0.5 | 127.8 tok/s | 86.2 tok/s | 108.8 tok/s (384 tokens) | 92.4% |
| 0 | 112.9 tok/s | 79.0 tok/s | Not comparable (49 tokens) | 84.8% |

All three arms reported zero expert file reads. At 0.5 the code verification window fell from 24.97 to 21.51 ms and its CPU expert component fell from 6.62 to 4.35 ms. Cold prefill was effectively flat (11.17 vs 11.18 s). The warm prefix window also became faster (27.15 to 22.63 ms), but committed fewer tokens (3.88 to 2.46 per window); the generated stream and draft acceptance differed. One trial per setting does not establish that the warm prefix regression persists across prompts or that either setting improves task quality. The 0.25 arm with mid-coverage adaptation disabled fell to 113.6 tok/s on code and ended the warm test after only 44 tokens.

The gateway's 0.25 production run lasted about 34.5 hours on a single native engine. Logs contain no repeat of the previous disk-full, SIGBUS or DFlash2 row-limit errors. The longest observed save committed 261,300 tokens and wrote 3.20 GB in 1.81 s. A separate 214,654-token archive was restored from disk. Neither is evidence of a near-256K restart-and-restore test. RAM admission still sometimes declined saves; those refusals did not kill the engine.

As of November 28 both GRUB profiles and the headless baseline use prior 0.5 (`{"route_prior": 0.5}`). The next prior comparison uses 0.25 and 0 as alternatives to the baseline. RAM and swap remain observations only for the benchmark.

## Durable archive retention

The Signal 2 archive index held 16 distinct conversations totaling 8.63 GiB, below its 32 GiB limit. The retention limit is now 32 entries, with the 32 GiB byte budget unchanged. A temporary test wrote 33 independent archives and confirmed the oldest was removed and the most recent 32 remained.

In the same production run the gateway accepted 4,758 of 5,030 save requests. The other 272 returned a RAM refusal, rather than a storage refusal. Native logs with an exact RAM reading show a typical save estimate of 129–130 MiB added to the shared 1,536 MiB conversation-cache floor. This patch changes retention only; save, restore and parking admission are unchanged.

## Shared headless RAM floor

This host now uses `"conversation_min_free_mib": 1280` in its headless settings, overriding the shared 1,536 MiB conversation floor on both GRUB profiles and in their benchmarks. It applies to the native paths that already use this floor, including saves and restores. File-backed conversation parking already caps its effective floor at 512 MiB, so that path retains its existing 512 MiB value. The context, pinned expert configuration and native estimates of per-operation demand are unchanged. Ten configuration and benchmark tests passed. The new RAM floor still needs a headless save and restore run.

The current async L2 writer remains off. It deep-copies K/V deltas before the queue applies its budget; its present budget and same-archive checks also stop counting an executing job as soon as it leaves the queue. The gateway updates its archive index on a successful HTTP response even when that response acknowledges an enqueue, before the manifest is committed. A bounded async design must size and reserve the snapshot before allocating it, keep work charged through commit, serialize writes to the same archive, and advance the index only after a successful manifest commit. It can use synchronous streaming for snapshots larger than the async budget.

## Concurrent save trial

The headless host now uses `"conversation_min_free_mib": 512` and `"l2_writer_budget_mib": 384` in its local settings. Both are configurable. Setting the writer budget to zero selects the synchronous path. The new engine can copy an existing V3 archive's small increment before releasing inference, then write it while the next turn runs. It sizes the live state, new checkpoints and K/V parts before copying them, includes the writer workspace in the estimate, checks current available memory, and holds one job's charge through commit. Full saves, compaction, and increments that exceed the available budget stay synchronous. A foreground turn finishing during an outstanding commit leaves that job as the only snapshot in flight.

The gateway skips preloading a file still being updated and records the new conversation prefix only on a successful completion from that native child. A refused or lost write leaves the previous confirmed index entry. Clean shutdown attempts to collect the outstanding completion before stopping the engine.

Six native cache tests and 38 Python tests passed (the focused 26 were rerun after the protocol cleanup). The V3 test covers the budget before copying, an executing job paused before commit, and a verified round trip. The gateway test covers success, write failure and child replacement. The SM86 engine is installed on the local boot path. Headless model throughput, RAM under overlapping write, and near-256K restart-and-restore validation remain pending.

## November 28 benchmark and December 1 production observation

The November 28 suite finished all four arms on the same engine and frozen expert profile. The configuration used the 512 MiB shared conversation floor and a 384 MiB async budget. The timed requests report decoding and prefix reuse, not an async-write A/B; the async evidence below comes from ordinary service logs.

| Prior | Code decode (1,536 tokens) | Cold 29K decode (768 tokens) | Warm 29K decode (384 tokens) | Cold / warm GPU expert hits |
| --- | ---: | ---: | ---: | ---: |
| 0.5 (baseline) | 130.8 tok/s | 89.0 tok/s | 153.3 tok/s | 88.0% / 91.6% |
| 0.25 | 125.4 tok/s | 79.5 tok/s | 138.7 tok/s | 85.0% / 87.7% |
| 0 | 139.0 tok/s | 70.8 tok/s | 116.6 tok/s | 76.5% / 79.6% |

No experts were fetched from disk. In the code workload, zero prior produced far more successful suffix matches: 1,106 of 1,114 suffix drafts accepted, against 42 of 72 on the baseline. The zero-prior result delivered 6.10 tokens per verification window at 43.84 ms per window, against 3.13 at 23.97 ms, and its p95 output gap rose from 28.64 to 68.32 ms. The hot-prefix outputs had the same hash across all three settings. There the zero-prior slowdown coincided with CPU expert work rising from 6.44 to 14.00 ms per window. These are throughput and latency measurements; task quality was not scored. Disabling mid-coverage adaptation at prior 0.5 yielded 117.8 / 76.4 / 148.0 tok/s on the three cases, so it stays enabled. The baseline's cached-image first content was 71.7 ms versus 5,424.1 ms on the cold image; this comparison includes the cold encoder setup.

The native log covers one production engine from November 28 through shutdown on December 1, about 81.6 hours. It shows 13,192 requests with a prompt-timing record, 3,876 queued and 3,876 committed background writes, no writer failure, no disk exhaustion or engine restart, and zero expert reads from model files. The most complete full save reached 262,135 tokens (3.21 GB in 13.26 seconds); the largest observed formal disk restore was 240,513 tokens (2.96 GB in 32.72 seconds). These were separate sessions, so a restart-and-restore test of the 262,135-token archive remains unverified. Systemd recorded 29.1 GiB peak memory and 5.3 GiB peak swap.

The retained gateway journal covers only part of this run. It records 1,939 async write acknowledgements at p50 120.5 ms and p95 176.5 ms, and 3,318 synchronous increments at p50 268.1 ms and p95 2,297.4 ms. These groups represent different increments selected by the budget, so they cannot be used as a paired speedup estimate. The retained journal has 11 RAM refusals across 6,179 gateway save requests. The native log separately shows 17 final save RAM refusals and 735 temporary SSD read-backs refused for RAM. The temporary tier still uses whole-image admission even for file-backed parking, and a transient refusal removes the entry. Testing the streamed parked reader for this tier, with a separate budget for retained state and preserving the entry on a transient refusal, is the next cache candidate. The formal archive directory ended near 30 GiB with 32 indexed, existing archives.

For the next boot, Signal 2 and Huihui use prior 0. The benchmark keeps prior 0 fixed across its baseline and remaining arms. The speed-only prior comparison was retired because it does not measure task quality. The RAM floor, writer budget and context did not change in this step. Existing formal archives remain readable; their stored states may have been produced with the former routing preference. The timed suite uses isolated caches.

## Temporary SSD read admission

The same production log recorded 1,310 temporary spill writes, 90 successful disk read-backs and 735 memory refusals among attempted disk read-backs. Another 37 snapshots were reused straight from the spill writer while their image was still in memory; those are not disk reads. The spill tier peaked at 30,990 MiB in the logged samples. It is independent of the formal V3 archive index. Successful spill reads had a median of 529 ms and a p95 of about 4.21 seconds, with a median snapshot of 14,861 tokens; the refused snapshots had a median of 73,376 tokens. The sample does not give a success latency for the larger refused snapshots.

On refused reads the median extra-memory estimate was 1,120 MiB and median available RAM was 951 MiB, with another 512 MiB floor applied per attempt. For 436 of 735 refusals even removing the floor would not have met the old whole-image estimate. This is a replay of the admission decision, not a measurement of memory needed by the actual I/O. A refused read can still fall back to another prefix. One logged request reused 17,463 of 18,038 prompt tokens from another snapshot after the preferred spill read was refused.

The spill reader removes its entry before trying the read and removes its temporary file even on a memory refusal. It uses the ordinary session reader, which charges the full decoded image even when K/V backing is file mapped. Formal preloads already have a parked reader that separates image capacity from transient read buffers. A spill adaptation should preserve valid files on transient refusal, reuse the parked reader with independent accounting for anonymous state and dirty mapped pages, and retain the whole-image guard when file backing is unavailable. A further optimization is to read only the K/V through a matched checkpoint when possible. No SSD reader changes are included in this revision.

## Bounded spill restore

Temporary spill restore now uses the parked reader when file-backed K/V is available. After validating the directory and counts it admits anonymous live/checkpoint state, read-ahead and I/O buffers, mapping overhead, and one existing 16 MiB destination segment. Each destination segment is backed by a preallocated file and written back before the next is populated. The live model state stays untouched during this read and validation. The destination is still a temporary copy; it is not a zero-copy archive mapping. The ordinary full-image check remains the fallback if the file mapping cannot be used. Temporary RAM or storage pressure leaves the original entry indexed; a successful ephemeral take or invalid archive removes it. Eviction skips a file being read.

In an isolated Btrfs synthetic test, a 75K-token snapshot had 1,248 MiB of K/V plus model state. The ordinary reader refused a 441 MiB synthetic budget, drawn from the available headroom in a previous production refusal. The bounded reader admitted 292 MiB with serial reads (340 MiB with read-ahead depth four) and produced identical K/V and checked live and checkpoint state. Sampling process RSS every 2 ms showed an additional 272 MiB during the serial read (304 MiB with read-ahead four). RSS does not include unreferenced filesystem cache, and the synthetic workload does not predict whole-system RAM or time to first token on the model. Both runs also checked that a missing backing directory falls back to full admission without dropping the source. Six native cache ctests passed.

The tested SM86 binary is installed for the next headless boot. The 512 MiB floor, 256K context, zero route prior and resident expert policy remain the same. The engine now logs the streamed estimate and available RAM before and after each successful temporary read. Model validation should use long alternating conversations that actually hit the temporary spill tier, with zero expert file reads, and compare resumed tokens, available RAM and swap, and first-content latency. Partial reads by checkpoint and zero-copy mapping are separate follow-ups.

[Follow-up source patch](signal2-follow-up.patch) applies on top of the existing 0.2.22 production source.
