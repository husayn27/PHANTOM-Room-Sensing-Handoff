# 20261130-pi5bench-01 — cycle-3 Pi 5 readiness benchmarks (MAC-MEASURED)

Date: 2026-11-30. Script: `phantom_pi5_bench.py` (stdlib + numpy + scipy,
deterministic, median of 9 repetitions). Tests: `test_phantom_pi5_bench.py`
(5 passed). Reproduce: `python3 phantom_pi5_bench.py`. No serial access; no live
processes or ports touched. All numbers MAC-MEASURED (Apple Silicon, Python
3.14.2); every Pi 5 figure below is an ESTIMATE using the 5–8x slowdown
convention of `docs/PHANTOM_PI5_COMPATIBILITY.md`.

Window: last contiguous 30 s of the sustained-20 Hz soak
(`recordings/bedroom/acquisition-20261130T032309Z-sustained-20hz/radar2/events.jsonl`,
kind=="csi_packet"): 599 packets, no gaps, same selection rule as
`phantom_wifi.diagnostics` (1 s gap / epoch break).

## 1. Representation fit/transform cost (phantom_csi_reps.py)

Median ms to evaluate the full motion-index series over the 30 s window
(13 sliding 4 s windows, hop 2 s), and per 4 s window:

| representation | ms / 30 s series | ms / 4 s window | Pi 5 EST ms / 4 s window |
|---|---|---|---|
| cusum | 42.4 | 3.26 | 16–26 |
| adaptive_background | 36.9 | 2.84 | 14–23 |
| median_residual | 19.3 | 1.48 | 7–12 |
| pca_residual | 10.4 | 0.80 | 4.0–6.4 |
| sanitized_phase | 4.3 | 0.33 | 1.7–2.7 |
| phase_diff_adjacent | 5.0 | 0.39 | 1.9–3.1 |
| phase_diff_reference | 4.6 | 0.36 | 1.8–2.9 |
| lowpass_smooth | 3.8 | 0.29 | 1.5–2.4 |
| wavelet_haar_motion | 3.4 | 0.26 | 1.3–2.1 |
| complex_iq | 2.9 | 0.23 | 1.1–1.8 |
| common_mode_removed | 2.0 | 0.15 | 0.8–1.2 |
| stft_band_ratio | 2.2 | 0.17 | 0.8–1.3 |
| raw_amplitude | 1.7 | 0.13 | 0.7–1.0 |
| amp_gain_normalized | 1.6 | 0.12 | 0.6–1.0 |
| spectral_entropy | 1.0 | 0.07 | 0.4–0.6 |
| autocorr_lag | 0.6 | 0.04 | 0.2–0.3 |
| subcarrier_correlation | 0.5 | 0.04 | 0.2–0.3 |
| fine_variance | 0.4 | 0.03 | 0.2–0.3 |

Verifies the sigproc-01 claim (`experiments/wifi-research/20261130-sigproc-01/REPORT.md`
section 4, "all fit the 0.4 s budget with >15x margin at Pi 5 estimates"): worst
case (cusum) is 3.26 ms per 4 s window MAC-MEASURED → ESTIMATE 16–26 ms on Pi 5,
still ≥15x inside the 400 ms hop. Real-soak numbers are within ~2x of
sigproc-01's synthetic-window measurements (same order; cusum is the most
expensive rep on both).

## 2. Live diagnostics path (phantom_wifi.diagnostics, cycle-3 additions)

Median of 9 on the same 599-packet window:

| component | MAC-MEASURED ms | Pi 5 ESTIMATE ms |
|---|---|---|
| diagnostics total (external) | 123.1 | 615–985 |
| internal compute_ms | 110.0 | 550–880 |
| phase decode (599 × iq_from_line + sanitize_phase_iq) | 84.3 | 420–675 |
| phantom_periodic.analyze_window (embedded) | 8.8 | 44–71 |

Prior reference (phase13-01 ledger entry): total ~331 ms, periodic ~32 ms on the
same 30 s window — this bench is ~2.7x faster on total, plausibly warm-cache /
machine-state differences; both are the same order and the same conclusion.
Phase decode dominated by per-packet `bytes.fromhex` + base64 decode; the
wrapped-phase list materialization for the UI is the other large term.

## 3. phantom_periodic.analyze_window standalone (20 Hz, 30 s)

8.8 ms median MAC-MEASURED (Phase 4 reference ~16 ms on a comparable window;
same order). Pi 5 ESTIMATE 44–71 ms against a 0.4 s hop: fits with >5x margin.

## 4. Full live tick with cycle-3 additions (ESTIMATE)

Deployed decision (csi_dual_radar, 23.2 ms median MAC-MEASURED, section 3 of
`docs/PHANTOM_PI5_COMPATIBILITY.md`) + per-hop cycle-3 additions:
worst-rep 4 s window 3.3 ms + periodic 8.8 ms + phase decode amortized over the
0.4 s hop (~8 packets, ≈1.1 ms) ≈ 36 ms MAC-MEASURED → ESTIMATE 180–290 ms on
Pi 5 at 5–8x. **The 0.4 s decision-hop budget still holds (ESTIMATE), with
~1.4–2.2x worst-case margin.** The full diagnostics refresh (ESTIMATE 615–985
ms on Pi 5) does NOT fit one hop; it is an on-demand workspace panel refresh,
asynchronous to the decision path, so it does not threaten the hop budget but
should stay off the per-hop critical path on Pi 5.
