# P2 batch 1 headless report

Status: **completed**

Started: 2026-12-08T14:15:37.200311+08:00
Candidate: `e1b492607be4331bd5107fb30e1684b2cfdf11eb29d2fe0d72299c3dbf39f07b`
Legacy baseline: `b08331e1091f22331ccf0a7a8c7198b28321fdefaab3fa2578d2a8e329af95fa`

## CPU and CUDA gates

```json
{
  "headless": {
    "ok": true,
    "detail": "headless selection accepted; process affinity=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]"
  },
  "profile_paths": {
    "tokenizer": true,
    "model": true,
    "pack": true,
    "ple": true,
    "dflash2": true,
    "adapter": true,
    "expert_profile": true,
    "vision_exe": true,
    "vision_mmproj": true
  },
  "gpu_preflight": {
    "ok": true,
    "detail": "11931/12288 MiB free; no compute process"
  },
  "ready_dag_determinism": {
    "ok": false,
    "control_status": "measured",
    "dag_status": "measured",
    "same_output_sha256": false,
    "fixed_pcie_frac": "0.15",
    "adaptive_fetch": "0",
    "workers": 19
  },
  "cuda_graph_memcheck": {
    "ok": true,
    "test_rc": 0,
    "memcheck_rc": 0
  },
  "pr24_p_core_bench": {
    "ok": true,
    "rc": 0,
    "cpu": 0
  },
  "pr24_e_core_bench": {
    "ok": true,
    "rc": 0,
    "cpu": 8
  },
  "C1_selected_no_loss_switches": {},
  "matrix": {
    "ok": true,
    "rows": 15
  }
}
```

## Decode matrix

| Arm | Status | Median tok/s | CPU expert ms/layer-window | Hit before→after | Avg drop mass | Job reduction | Per-run tok/s | Hash stable |
|---|---:|---:|---:|---:|---:|---:|---|---|
| ready_dag_off_fixed_pcie_015_64tok | measured | None | 16.06 | — | None | None | [] | True |
| ready_dag_on_fixed_pcie_015_64tok | measured | None | 16.97 | — | None | None | [] | True |
| B0_candidate_base | measured | 69.0 | 8.875 | — | None | None | [69.0, 70.1, 68.1] | False |
| B0_legacy_prod | measured | 68.8 | 9.11 | — | None | None | [72.4, 68.8, 67.0] | False |
| A1_pr23_calibration_dampener | measured | 73.1 | 8.17 | — | None | None | [69.3, 73.1, 74.5] | False |
| A2_gu_fused_pipe0 | measured | 70.7 | 8.87 | — | None | None | [68.4, 70.7, 73.1] | False |
| A3_gu_fused_pipe1 | measured | 71.0 | 8.97 | — | None | None | [67.9, 71.0, 71.0] | False |
| A4_nt_asymmetric | measured | 70.4 | 8.725 | — | None | None | [69.7, 70.4, 71.4] | False |
| A4_nt_asymmetric_stats_diagnostic | measured | None | 9.98 | — | None | None | [] | True |
| A5_lookahead_64 | measured | 71.6 | 8.81 | — | None | None | [69.2, 71.6, 72.7] | False |
| A6_cpu_spin_prefetch | measured | 70.1 | 9.05 | — | None | None | [70.1, 70.4, 68.5] | False |
| C1_combined_positive_no_loss | measured | 69.2 | 9.055 | — | None | None | [71.7, 69.2, 67.4] | False |
| C2_conservative | measured | 68.9 | 8.91 | — | None | None | [64.8, 69.7, 68.9] | False |
| C3_balanced | measured | 66.8 | 8.885 | — | None | None | [64.7, 66.8, 69.8] | False |
| C4_aggressive | measured | 68.8 | 8.65 | — | None | None | [69.7, 66.3, 68.8] | False |

## Interpretation notes

The service was held closed to external clients while this one-shot queue ran. Formal throughput requests used no per-window trace; the A4 asymmetric-PCIe diagnostic was recorded separately.
The RAM-only test profile disabled disk session snapshots and engine spill; after this script exits, the established launcher continues into the current production API.
