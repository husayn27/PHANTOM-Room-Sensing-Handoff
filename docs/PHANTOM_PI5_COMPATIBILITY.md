# PHANTOM on Raspberry Pi 5: compatibility and feasibility assessment

Status: AUDIT + ESTIMATES. **No physical Raspberry Pi measurements exist.** Everything
below is either (a) a code/artifact audit on this repo, (b) a measurement on the
development Mac (Apple Silicon, Python 3.14.2), explicitly labeled MAC-MEASURED, or
(c) an ESTIMATE for the Pi 5 (quad-core Cortex-A76 @ 2.4 GHz), explicitly labeled as
such. One arm64 datapoint exists from Phase 9: the engine was run in Debian arm64
containers on the M1 Mac (not on Pi hardware). A pre-existing deployment guide is at
`PHANTOM_PI5_DEPLOYMENT.md` (services, ports, systemd units in `deploy/pi5/`).

Last updated: 2026-11-30.

## 1. Dependency audit

Live host stack (collector `phantom_hardware.py`, fusion engine `phantom_adaptive.py`,
`csi_*` modules, Studio `phantom_app.py` / `phantom_studio.py`, Phase 9 layer):

| Package | Where used | ARM64 (aarch64) availability |
|---|---|---|
| Python stdlib only (`http.server`, `threading`, `json`, `math`, `base64`, `zlib`) | collector, packet decode, Studio/Studio-9 servers | yes |
| numpy | all feature code | yes (manylinux aarch64 wheels + Raspberry Pi OS apt) |
| scipy | feature/signal helpers (via requirements) | yes (aarch64 wheels; apt `python3-scipy`) |
| scikit-learn | deployed RF experts | yes (aarch64 wheels; apt `python3-sklearn`) |
| joblib | model (de)serialization | yes (pure Python) |
| pyserial | UART ingestion | yes (pure Python) |

`requirements-presence.txt` pins numpy 2.4.2, scipy 1.17.0, scikit-learn 1.8.0,
joblib 1.5.3, pyserial 3.5 — all available on aarch64. No other runtime dependencies
were found in the live pipeline imports (audit of top-level imports of
`phantom_studio.py`, `phantom_hardware.py`, `phantom_adaptive.py`, `csi_live_model.py`,
`csi_features.py`, `phantom_wifi.py`, `csi_metrics.py`, `phantom_app.py`,
`phantom_temporal.py`, `phantom_anomaly.py`).

**torch is OPTIONAL, not required, in the live app.** It appears only inside guarded
`try: import torch` blocks in `phantom_app.py` (optional CNN checkpoint for deep
explainability; falls back to `cnn_model: {"available": False}`), and in offline
research tooling (`phantom_wifi_study.py`, `phantom_train.py`, `csi_cnn.py`,
`presence_cnn.py`, `phantom_five_prelim.py`, `phantom_wifi_benchmark.py`,
`phantom_research.py`). The torch-free path is formally verified per
`PHANTOM_PI5_DEPLOYMENT.md`: the full test suite passed in a clean Python 3.11 venv with
no PyTorch (test_phantom_app 9/9, test_phantom_uncertainty 7/7). If torch were ever
wanted on the Pi, official aarch64 CPU wheels exist (ESTIMATE: several hundred MB
install, ~250 MB+ idle RAM — the existing deployment guide omits it deliberately).

## 2. Live pipeline CPU cost

MAC-MEASURED (30.6 min sustained 20 Hz soak,
`experiments/wifi-research/rate-study-04-sustained-20hz/results.json`):

- Collector process: ~6.6% of one core.
- Studio process (serving + fusion): ~43% of one core.

ESTIMATE for Pi 5: the Cortex-A76 @ 2.4 GHz delivers roughly 1/4 to 1/8 of the
single-thread throughput of the Apple Silicon performance core used in the soak
(widely published benchmark ratios; not measured on our workload). Scaling linearly:

- Collector: ~15–50% of one Pi core — fits comfortably.
- Studio/fusion: ~100–350% of one core equivalent, i.e. it may need 1–2.5 Pi cores at the
  current Mac workload. The Studio process is threaded (ThreadingHTTPServer) and the Pi
  has 4 cores, so total capacity is not the concern; per-tick latency is (section 4).
  The 43% Mac figure includes dashboard HTTP serving and JSONL journal tailing, which a
  headless deployment can shed.

Supporting arm64 datapoint (Phase 9, `PHASE9_RESULTS.md`): in Debian arm64 containers on
the M1 Mac the full engine ran decisions in 22–23 ms, with the Phase 9 layer adding ~1 ms.

## 3. Real-time requirements

Two distinct budgets:

1. **Packet ingestion at 20 Hz (50 ms period).** Per-packet work is base64 decode + CRC +
   JSON/CSV parse + feature window append — the collector did this at 6.6% of one Mac
   core (MAC-MEASURED). ESTIMATE on Pi: well under 50 ms per packet even at 5–8x slowdown
   (≈3–25 ms). Delivered-rate risk on Pi is more likely USB-serial and OS scheduling than
   CPU; the Mac soak held 19.93–19.97 Hz with p99 excess latency ≤ 7.6 ms.
2. **Decision cadence.** Decisions run at a 0.4 s hop (2.5 Hz), not 20 Hz. MAC-MEASURED
   per-decision cost, expert `predict_proba` + fusion, excluding feature extraction
   (`experiments/wifi-research/20261129-ablation-01/results.json`):

| Condition | median | p95 |
|---|---|---|
| csi_only | 7.8 ms | 11.5 ms |
| radar1_only | 7.8 ms | 11.2 ms |
| radar2_only | 7.7 ms | 8.9 ms |
| dual_radar | 15.6 ms | 17.3 ms |
| csi_dual_radar (deployed) | 23.2 ms | 28.3 ms |
| full_context | 23.2 ms | 26.6 ms |

ESTIMATE for Pi 5 at 4–8x single-thread slowdown: deployed decision ≈ 90–185 ms median
against a 400 ms hop — fits, with margin shrinking if feature extraction (excluded from
the numbers above) and Phase 9/10 layers (+~1 ms arm64-container, MAC-MEASURED) and HTTP
serving contend on the same core. Verdict: **20 Hz ingestion + 2.5 Hz decisions fit the
Pi 5 budget with room; this is an estimate, not a measurement.**

## 4. Model sizes on disk (measured)

Deployed adaptive-fusion experts (`experiments/phase8-adaptive-20261128/run-01/models/final/`):

- csi1.joblib 56 KB, radar1.joblib 48 KB, radar2.joblib 56 KB → ~160 KB total;
  holdout variants 40–56 KB each. RAM footprint at load is the same order (ESTIMATE: <5 MB).

Experimental CNN checkpoints (torch, not deployed):

- `experiments/phase7-prelim-20261128/run-02/models/*/weights.pt`: 8–24 KB
  (csi_only-cnn 20 KB, full-cnn 24 KB, radar CNNs 8–12 KB).
- `experiments/phase4-20261119/research-final/*-cnn/weights.pt`: ~44 KB each.

Storage and memory are non-issues on any Pi 5 SKU (4/8 GB).

## 5. Torch-free deployment path and quantization

- Default path (recommended): sklearn-only, torch omitted. Verified test-suite support
  (section 1). Deployment units already exist in `deploy/pi5/`.
- If a CNN candidate were ever promoted: the checkpoints are 8–24 KB and 0.08–0.14 ms
  per-window on this Mac (run-03 latency column), so quantization is unnecessary;
  options ranked by effort: (1) keep torch CPU aarch64 wheel, (2) export to ONNX and run
  with onnxruntime (aarch64 wheels available) — the sklearn RFs are also convertible via
  skl2onnx/hummingbird but there is no reason to: 56 KB joblib RFs at 9 ms/window need no
  accelerator. ESTIMATE throughout; no ONNX export has been attempted.

## 6. Cycle-3 additions (MAC-MEASURED 2026-11-30, bench 20261130-pi5bench-01)

Benchmark: `phantom_pi5_bench.py` (median of 9, deterministic) on a real 30 s,
20 Hz window (599 csi_packet events, no gaps) from the sustained-20 Hz soak.
Full data: `experiments/wifi-research/20261130-pi5bench-01/results.json` +
`REPORT.md`. All numbers in this section are MAC-MEASURED; Pi 5 figures are
ESTIMATE at the 5–8x slowdown convention used throughout this document.

**Representation cost (phantom_csi_reps.py).** Per 4 s window on the real
window: worst case cusum 3.26 ms, adaptive_background 2.84 ms, pca_residual
0.80 ms, all others < 1.5 ms. Pi 5 ESTIMATE worst case 16–26 ms per window.
This verifies the sigproc-01 claim (section 4 of
`experiments/wifi-research/20261130-sigproc-01/REPORT.md`) that every
representation fits the 0.4 s decision-hop budget with >15x margin at Pi 5
estimates; the real-soak numbers match sigproc-01's synthetic-window
measurements within ~2x.

**Live diagnostics path (phantom_wifi.diagnostics incl. cycle-3 phase decode +
periodic analysis).** MAC-MEASURED medians: total 123.1 ms (internal
compute_ms 110.0), phase decode (599x iq_from_line + sanitize_phase_iq) 84.3 ms,
embedded analyze_window 8.8 ms. Prior measurement (20261130-phase13-01): total
~331 ms, periodic ~32 ms — same order, same conclusion. Pi 5 ESTIMATE for a
full diagnostics refresh: 615–985 ms — exceeds one 0.4 s hop, but this is an
on-demand workspace panel refresh, asynchronous to the decision path.

**phantom_periodic.analyze_window standalone (20 Hz, 30 s).** 8.8 ms
MAC-MEASURED (Phase 4 reference ~16 ms; same order). Pi 5 ESTIMATE 44–71 ms.

**Full live tick with cycle-3 additions.** Deployed decision 23.2 ms (section 3)
+ worst-rep window 3.3 ms + periodic 8.8 ms + phase decode amortized per hop
(~1.1 ms) ≈ 36 ms MAC-MEASURED → ESTIMATE 180–290 ms on Pi 5. **The 0.4 s
decision-hop budget still holds (ESTIMATE), ~1.4–2.2x worst-case margin**,
provided the diagnostics panel refresh stays off the per-hop critical path.

## 7. Known gaps and honest limits

- No Pi hardware has run any part of this stack. The only arm64 execution is Phase 9's
  Debian arm64 container on the M1 Mac.
- The 43%-of-core Studio figure is a full desktop session (serving UI + journal tail);
  the headless Pi service topology may be lighter, but that is an ESTIMATE.
- USB-serial behavior of the CP2102 bridges under Raspberry Pi OS is untested; the rate
  study showed the 115200 b64 link at 0.82 utilization with an 18% headroom, so any Pi-side
  serial latency regression should first fall back to the documented 10 Hz build.
- Python 3.14.2 is the host version; the torch-free verification used 3.11. Raspberry Pi
  OS Bookworm ships 3.11 — aligned with the verified environment, not with the Mac's.
