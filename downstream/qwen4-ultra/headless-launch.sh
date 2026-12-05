#!/usr/bin/bash
# Local headless launcher for the Qwen4 Ultra GRUB profile.
engine="${STRATA_Q4_ULTRA_ENGINE:-${HOME}/.local/share/strata/local-engines/qwen4-ultra/047933efa/strata-q4-lite}"
for arg in "$@"; do
    if [[ "$arg" == --serve ]]; then
        exec "$engine" "$@" --chunk 256 --prefill-stage --prefill-stage-buffers 2 --prefill-super-chunk 4096 --mtp-prefill-chunk 256 --vram-reserve 1664
    fi
done
exec "$engine" "$@"
