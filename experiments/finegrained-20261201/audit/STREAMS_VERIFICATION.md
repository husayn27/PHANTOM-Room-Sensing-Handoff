# Ph2 — Streams verification

Trials: 64 (all 64 done, valid+questionable). Originals untouched (dataset.npz read-only).

## Summary
- **n_trials**: 64
- **csi_loss_pct_median**: 2.12
- **csi_loss_pct_max**: 15.07
- **grid_coverage_median**: 1.0
- **grid_coverage_min**: 0.978
- **seq_monotonic_all**: True
- **radar_aux_monotonic_all**: True
- **grid_within_meta_all**: True
- **overlap_min_s**: 5.39
- **align_median_ms_worst**: 23.1
- **align_p95_ms_worst**: 50.2
- **align_max_ms_worst**: 207.5
- **raw_gap_p99_ms_worst**: 197.5
- **crc_failures_dataset**: 0
- **worst_coverage_trials**: [(0.978, 'T054'), (1.0, 'T001'), (1.0, 'T002'), (1.0, 'T002r1'), (1.0, 'T004'), (1.0, 'T005')]

## Checks
- Packet ordering (csi_seq strictly increasing, all trials): PASS
- Radar/aux timestamps monotonic: PASS
- Grids inside trial boundaries (±1 s guard): PASS
- Median CSI loss 2.12% (worst 15.07%), dataset CRC failures: 0
- Grid alignment (valid points, nearest raw sample): worst-trial median 23.1 ms, worst p95 50.2 ms, worst max 207.5 ms
- Raw inter-packet gap p99 worst-trial: 197.5 ms. Gaps below the 0.5 s mask threshold are linearly interpolated and remain 'valid': spectral/derivative features must not treat interpolated spans as measured high-frequency content (see Ph4 caveat).
- Minimum 4-stream overlap 5.39 s (shared mono_ns clock domain)

## What earlier extraction discarded (audit R1, verified here)
- Phase: `csi_phase_uw` + `csi_phase_adj` now preserved per trial; shipped reps used `|z|` only.
- Temporal structure: native 20 Hz complex stream + validity mask kept; shipped reps collapsed windows to per-subcarrier mean/std.
- Background: raw amplitude kept; `bgsub` (empty-room-relative) was available in the rep library but never shipped.

## Worst-coverage trials (grid mask)
- T054: coverage 0.978
- T001: coverage 1.0
- T002: coverage 1.0
- T002r1: coverage 1.0
- T004: coverage 1.0
- T005: coverage 1.0
