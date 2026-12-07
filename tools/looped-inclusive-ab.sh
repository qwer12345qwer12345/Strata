#!/usr/bin/env bash
# Run the SAME fresh-process benchmark command in each arm; use a profile, --resident-experts,
# --pcie-mode kernel, positive PCIe share and adapt cadence/swaps, single CUDA GPU, Looped adapter.
# Usage: bash tools/looped-inclusive-ab.sh ./your-benchmark.sh [args...]
set -euo pipefail
test "$#" -gt 0 || { echo "usage: $0 BENCHMARK [args...]" >&2; exit 2; }
out=${STRATA_AB_LOG_DIR:-logs/looped-inclusive}
mkdir -p "$out"
run_arm() {
    local name=$1 pin=$2 damp=$3 inc=$4
    shift 4
    env -u STRATA_ADAPT_CHECKRES -u STRATA_ADAPT_FETCH_VERIFY \
        STRATA_ADAPT_FETCH=2 STRATA_ADAPT_NOWAIT=1 STRATA_ADAPT_LAG=1 STRATA_ADAPT_EVICT_SYNC=1 \
        STRATA_CACHE_PIN_FRAC="$pin" STRATA_ADAPT_DAMPENER="$damp" STRATA_EXPERT_INCLUSIVE_HOST="$inc" \
        STRATA_DIAG_FETCH=1 STRATA_ADAPT_DAMPENER_HITS=2 STRATA_ADAPT_DAMPENER_HISTORY=8 \
        STRATA_ADAPT_DAMPENER_MAX_SWAPS=4 STRATA_ADAPT_DAMPENER_MAX_BYTES=8388608 \
        STRATA_ADAPT_DAMPENER_MAX_SYNCS=2 STRATA_ADAPT_DAMPENER_PROTECTION=16 \
        STRATA_ADAPT_DAMPENER_COOLDOWN=8 STRATA_ADAPT_DAMPENER_ANCHOR=2.0 \
        STRATA_VERIFY_DEVICE_PLAN=0 STRATA_VERIFY_DEVICE_HITS=0 STRATA_MEGAKERNEL=0 \
        STRATA_ADAPT_OVERLAP=0 STRATA_ADAPT_ASYNC=0 STRATA_RESIDENT_PIN=1 \
        STRATA_FS_SLOTS=0 STRATA_EXCHANGE_ROTATE=0 STRATA_RAM_ADAPT=0 STRATA_RAM_ADAPT2=0 \
        "$@" 2>&1 | tee "$out/$name.log"
    if [[ "$inc" == 1 ]]; then
        grep -q 'Inclusive Host ACTIVE: immutable full mirror' "$out/$name.log" ||
            { echo "$name: Inclusive did not activate; do not use as an Inclusive result" >&2; return 1; }
        grep -q 'strata fetch_window epoch=' "$out/$name.log" ||
            { echo "$name: missing fetch telemetry" >&2; return 1; }
        if grep 'strata fetch_window epoch=' "$out/$name.log" | grep -Eq 'copyback_(bytes|syncs)=[1-9][0-9]*'; then
            echo "$name: nonzero direct-fetch copyback in Inclusive" >&2; return 1
        fi
    fi
    if [[ "$damp" == 1 ]]; then
        grep -q 'Fetch dampener ACTIVE (profile anchors=soft)' "$out/$name.log" ||
            { echo "$name: dampener or profile Soft Anchor inactive" >&2; return 1; }
    fi
}
run_arm A_exclusive_pin25 0.25 0 0 "$@"
run_arm B_exclusive_pin0 0 0 0 "$@"
run_arm C_exclusive_tight 0.25 1 0 "$@"
run_arm D_inclusive_pin25 0.25 0 1 "$@"
run_arm E_inclusive_tight 0.25 1 1 "$@"
