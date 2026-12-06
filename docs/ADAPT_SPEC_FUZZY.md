# Adaptive DFlash2 verify windows and guarded fuzzy verification

Both experiments default to off. The implementation targets CUDA/HIP single-GPU, non-batch, non-split DFlash2 CLI and solo serve decode. MTP, multi-GPU, pipeline, batch and teacher-forced paths keep their existing behavior. Fuzzy requires unbiased, unpenalized greedy target sampling and is disabled for serve logprobs. It changes output: it is not lossless.

## Adaptive windows

Use the existing working model flags and configure a neural cap of 6 (see commands below). The verifier capacity and --mtp-max-t bound the neural width. A width includes the anchor row, so T=6 offers five drafts. When enabled, the new controller overrides the neural confidence/cost window rule, not suffix selection; legacy learning-size probes are disabled. The DFlash2 draft head still prepares the configured maximum number of candidates; only verification width changes. No additional tokens are committed by the controller. The original exact comparison and commit/rollback determine the prefix.

The controller measures emitted committed tokens, natural round wall time from selection through draft without an extra commit fence, CPU/PCIe distinct expert count and the sum of their actual layer blob sizes. These bytes are logical non-VRAM expert weight demand, not physical PCIe bus traffic or disk-read bytes. Expert reuse is 1 - distinct routed experts / routed entries. Mixed lookup-chain and suffix rounds are accounted for separately and excluded from the neural score. The all-resident zero-doorbell graph has no host routing counters; those rounds do not train the controller rather than inventing reuse. By default the original asynchronous commit/next-round preparation overlap is preserved. Outstanding commit work may be charged at the next round's existing synchronization point; these are pipeline wall-time samples, not isolated per-window GPU service times. Set STRATA_ADAPT_SPEC_SYNC_TIMING=1 only for diagnostic per-round fencing, which can reduce overlap. Existing request-finalization synchronization is unchanged.

| Environment | Default | Meaning |
|---|---:|---|
| STRATA_ADAPT_SPEC | 0 | Enable adaptive verify width |
| STRATA_ADAPT_SPEC_SYNC_TIMING | 0 | Diagnostic commit fence per timed round; leave off for production/A-B |
| STRATA_ADAPT_SPEC_HISTORY | 64 | Recent rounds, 32..512 |
| STRATA_ADAPT_SPEC_COOLDOWN | 12 | Eligible rounds between switches |
| STRATA_ADAPT_SPEC_EXPLORE_EVERY | 24 | Eligible rounds before a probe |
| STRATA_ADAPT_SPEC_PROBE_ROUNDS | 4 | Probe duration, 2..16 |
| STRATA_ADAPT_SPEC_HYSTERESIS | 0.08 | Relative score improvement |
| STRATA_ADAPT_SPEC_LOW_ACCEPT | 0.30 | Low acceptance shock threshold |
| STRATA_ADAPT_SPEC_COLD_MIB | 32 | Cold weight MiB per committed token reference |
| STRATA_FUZZY_VERIFY | 0 | Enable lossy experiment |
| STRATA_FUZZY_TOP_K | 4 | Candidate rank threshold |
| STRATA_FUZZY_DELTA_LOGIT | 0.35 | Raw target logit gap |
| STRATA_FUZZY_CONFIDENCE | 0.85 | Reject when top-1 softmax confidence is at least this |
| STRATA_FUZZY_ALLOW_CJK | 1 | Allow ordinary Han pieces |
| STRATA_FUZZY_GUARD_PATH | unset | Binary target vocabulary guard |
| STRATA_FUZZY_TOKENIZER_SHA256 | unset | Optional expected lowercase SHA256 of tokenizer.json |

## Vocabulary guard

Run from repository root:

    python3 tools/build_fuzzy_vocab_guard.py /path/to/tokenizer.json /path/to/fuzzy.guard
    export STRATA_FUZZY_GUARD_PATH=/path/to/fuzzy.guard
    export STRATA_FUZZY_TOKENIZER_SHA256=$(sha256sum /path/to/tokenizer.json | cut -d' ' -f1)

If the target head has padded IDs, pass --vocab-size HEAD_ROWS; padding is exact-only. Use the tokenizer for the actual target model, not draft_vocab.bin. File format: ASCII STFUZ002, little-endian uint32 vocabulary size, SHA256 of original tokenizer JSON (32 bytes), then one byte per ID (0 exact-only, 1 ASCII word, 2 ordinary Han). The engine loads the table at head initialization, validates magic, size, nonzero fingerprint, optional pinned fingerprint, payload values and EOF, and protects configured EOS IDs. A missing/invalid file fails closed. Regenerate existing guards: STFUZ001 is rejected to prevent using the old lexical policy; the binary layout is unchanged. Matching size alone cannot prove tokenizer identity; pin the SHA in experiments.

ASCII words and ordinary Han pieces can pass. Numbers, punctuation, structural markers, special and added IDs, code keywords, standalone logical/negation and Boolean/null words (不/非/无/未/没/否 and not/no/never/true/false/null/none/nil, including ASCII case variants and a single leading space), fullwidth punctuation, malformed bytes, tabs, newlines and indentation are exact-only. Both proposed and replaced token must pass. The bitmap does not know contextual code identifiers, cross-token keywords, or semantics. Fuzzy is opt-in and must be evaluated for quality independently of A.

The original argmax graph is unchanged. Only a guard-approved mismatch enters the lazy full-logits path, once per window if fused argmax was used. Exact and fuzzy accept counts are reported separately, after emitted-length clipping. The verifier checks that the recomputed target really is a maximum. The original GDN/KV/ring commit path takes the accepted prefix.

## Build and test

    cmake -S engine -B build-spec-cpu -DSTRATA_BUILD_CONVERSATION_TESTS=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=OFF
    cmake --build build-spec-cpu --target adaptive_fuzzy_test -j2
    ctest --test-dir build-spec-cpu -R 'adaptive_fuzzy_test|fuzzy_vocab_guard_test' --output-on-failure

CUDA build (retain other flags from the known-working local build; keep the production verifier capacity of 16 for Suffix Lookup):

    cmake -S engine -B build-spec-cuda -DSTRATA_ENABLE_CUDA=ON -DSTRATA_WINDOW_MAX_T=16 -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_BUILD_CONVERSATION_TESTS=ON
    cmake --build build-spec-cuda -j2

## RTX 3080 12 GB A/B (commands, not measured results)

Use the same model, native head, expert profile, RAM/VRAM limits, cache and KV flags for every arm. Set ENGINE to the built strata executable. COMMON contains the existing working pack/native/profile arguments, excluding spec, draft, and prompt arguments. PACK_MTP is the directory supplying draft_vocab.bin. DF2 is the DFlash2 pack. Use identical pretokenized prompts for Chinese reasoning, long Chinese prose, code, and copied text. In this matrix the maximum verify allocation is held constant, and --mtp-max-t bounds the neural arm. Run with suffix=0 and suffix=3 separately.

    mkdir -p spec-ab
    run_arm() {
      local prompt=$1 suffix=$2 arm=$3 k=$4 adapt=$5 fuzzy=$6
      local log="spec-ab/${prompt}-suffix${suffix}-${arm}"
      STRATA_ADAPT_SPEC="$adapt" STRATA_ADAPT_SPEC_SYNC_TIMING=0 STRATA_FUZZY_VERIFY="$fuzzy" STRATA_SPEC_TRACE="$log.trace" \
        "$ENGINE" generate "${COMMON[@]}" --draft dflash2 --draft-fallback none --mtp "$PACK_MTP" \
        --draft-model "$DF2" --spec 6 --draft-cap 6 --mtp-max-t "$k" --spec-min-p 0 --draft-conf 0 \
        --suffix-draft "$suffix" --lookup-chain 0 --greedy --tokens-file "$prompt.ids" --max-new 512 \
        > "$log.out" 2> "$log.log"
    }
    for prompt in chinese reasoning code repeat; do
      for suffix in 0 3; do
        for k in 2 3 4 6; do run_arm "$prompt" "$suffix" "static$k" "$k" 0 0; done
        run_arm "$prompt" "$suffix" adapt 6 1 0
        run_arm "$prompt" "$suffix" fuzzy 4 0 1
        run_arm "$prompt" "$suffix" combined 6 1 1
      done
    done

Repeat with the same seeds, compare emitted token IDs and existing ring/rollback tests before claiming exact cross-width equivalence. Compare overall committed tok/s, p95/p99 per width, miss bytes, reuse, acceptance by source and fuzzy task correctness; do not count fuzzy acceptance as an exact speedup. The existing target arithmetic may round differently across batch shapes; hardware parity has not been established. GPU builds and RTX 3080 measurements are required before review.
