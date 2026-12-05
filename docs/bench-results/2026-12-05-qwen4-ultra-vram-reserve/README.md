# Qwen4 Ultra headless VRAM reserve

## Host and test

- GPU: RTX 3080 12 GB
- The desktop session was active. `nvidia-smi` reported 11 MiB used before the runs.
- Engine: Strata 0.1.74.4, commit `047933efa`
- Model: Qwen4 35B A3B Ultra, PLE Q8, MTP with `spec=2`
- Both runs used 256-token engine chunks, 4,096-token prefill super-chunks, two staging buffers, and 24 generated tokens after prompts of 24,576 and 73,728 tokens.
- These are one-run memory and latency checks. The GPU was idle before each run. No headless GRUB boot was performed.

## Results

| `--vram-reserve` | Experts on card | Free after ready | Free after 24K prompt | Free after 72K prompt | 72K prefill | 24-token decode |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,792 MiB | 6.06 GiB, 2,059 experts | 304 MiB | 268 MiB | 252 MiB | 68.124 s | 827.0 ms |
| 1,664 MiB | 6.18 GiB, 2,108 experts | 176 MiB | 140 MiB | 124 MiB | 68.168 s | 822.0 ms |

Both runs completed prefix reuse, cancellation, a subsequent short request, and the 72K prompt. The lower reserve placed another 49 experts, about 123 MiB, on the card. The single-run prefill and decode differences are too small to call a speed improvement.

## Production choice

The headless launcher uses 1,664 MiB. This is the lower of the two fully exercised settings and leaves 124 MiB free after the 72K prompt. The option is an allocation floor before later MTP, CUDA graph, and request allocations, so its numeric value does not equal idle memory after startup. The installed system profile still contains 1,536 MiB, and the wrapper appends 1,664 MiB after it, so the engine uses the latter value.
