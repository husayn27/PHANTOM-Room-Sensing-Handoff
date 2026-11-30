# PHANTOM Wi-Fi handoff (bedroom recovery + Wi-Fi-centric study)

Status: COMPLETE (all seven phases). Last updated 2026-11-29 23:05 EST.
This document is the persistent handoff for the seven-phase Wi-Fi-centric PHANTOM effort:
CSI primary, radars supplementary, bedroom as an independent environment, all data preserved.

## Hardware inventory and recovery path

- TX node ("radar1", mmWave + Wi-Fi CSI transmitter): MAC `30:76:f5:94:40:f8`, port `/dev/cu.usbserial-4`.
- RX node ("radar2", mmWave + CSI log + ADXL345 + TEMT6000): MAC `e0:8c:fe:e6:79:d0`, port `/dev/cu.usbserial-0001`.
- Both are CP2102 bridges; port names can change after replug. ALWAYS verify identity with
  esptool `read_mac` before flashing:
  `/Users/shivam/.espressif/python_env/idf5.4_py3.10_env/bin/python -m esptool --port <port> read_mac`
- Deployed (pre-study) builds, verified on-chip 2026-11-29:
  - TX: `experiments/phase6-20261128/firmware/tx-radar-passive-v1/build/phantom_tx_radar.bin`
  - RX: `experiments/phase6-expansion-20261128/firmware/rx-peripherals-v1/build/phantom_rx_aux.bin` (115200 console, text CSV CSI at 5 Hz)
- App-only backups: `backups/bedroom-before-rate-study-20261129/{tx-app.bin,rx-app.bin,manifest.json}`.
- Recovery procedure (documented in the backup manifest): flash ONLY the app partition,
  `write_flash 0x20000 <deployed build bin>` at the port chosen by MAC, then `verify_flash`.
  NEVER rewrite bootloader, partition table, or NVS.
- Do not disturb other tenants on this machine: ports 8008 and 8765 (CircuitIQ), 8000/8517/8523.
  Background launcher refuses inline `/dev/` paths; use `run_bedroom_live.sh` or `$(ls /dev/...)`.

## Phase 1 — hardware recovery (DONE 2026-11-29)

- Both chips verified by MAC and `verify_flash` against the deployed builds above.
- Baseline bedroom acquisition (deployed firmware, text CSI 5 Hz, ~10 min, operator-reported empty):
  `recordings/bedroom/acquisition-20261130T023015Z-baseline` — radar1 4401, radar2 4411,
  CSI 2171, aux 4389 frames, 0 CSI corruption.

## Phase 2 — CSI rate study (DONE; 20 Hz compact b64 @ 115200 ADOPTED)

- Tooling: `phantom_csi_rate_study.py` (+ tests), TX sweep firmware `firmware-experiments/csi-rate-study-v1/tx`,
  fixed-rate builds `build-fixed-10` / `build-fixed-20`, RX variants text-921600 / text-460800 / b64-115200 / b64-460800.
- Sweep results (`experiments/wifi-research/rate-study-0{1,2,3}-*/results.json`):
  - text @ 921600: 2–4% serial corruption at every rate — FAIL.
  - text @ 460800: 1–3% loss/malformed at 5–10 Hz; RX output silent at 274.8 s in the 20 Hz stage — FAIL.
  - compact b64 @ 115200: 5/10/20 Hz PASS (loss 0.5/0.2/0.3%, 0 corruption, p99 excess latency ≤ 30 ms);
    50/100 Hz saturate the link (util 1.0, ~26 Hz delivered, firmware queue drops, radar2/aux collapse).
- Sustained soak (`recordings/bedroom/acquisition-20261130T032309Z-sustained-20hz`, 30.6 min, cohorts
  rx-csi-compact-b64-115200-v1 / tx-csi-fixed-20hz-v1), analysis in
  `experiments/wifi-research/rate-study-04-sustained-20hz/results.json`:
  7 segments x 300 s ALL PASS — loss 0.13–0.37%, 0 rejected lines, 0 firmware queue drops, 0 firmware
  faults, delivered 19.93–19.97 Hz, serial utilization 0.82, p99 excess latency 3.1–7.6 ms,
  radar1/radar2/aux steady at 10.00 Hz, collector CPU ~6.6%, Studio CPU ~43%. reliable: true.
- DECISION (2026-11-29): **adopt 20 Hz compact b64 @ 115200** as the bedroom CSI configuration.
  Rationale: highest rate that passed every reliability criterion in the sweep AND a 30-minute
  sustained soak; 82% link utilization is thin margin, so if future soaks show degradation,
  fall back to 10 Hz (build-fixed-10, sha256 89745bd9…, same RX firmware).
- Firmware NOW FLASHED (kept): TX `build-fixed-20` sha256 a5976fa4d1413ea98086319bd490163f60171551ad93ee3ab4909f95ce468334;
  RX `build-b64-115200` sha256 f6ca80cbc9cbe655f7598ed1b10ccb2032a3061ac957c286933bbc89398dbf8c.
- REVERT path (unchanged): flash the deployed builds from the Phase 1 manifest
  (`backups/bedroom-before-rate-study-20261129/manifest.json`) and run the collector without the
  cohort overrides; the deployed stack (text CSI 5 Hz @ 115200) is untouched by this decision.
- Host support (all committed in this change set): compact `CSI_B64` rows in `csi_packet.py`,
  `phantom_hardware.CSIParser`, `phantom_commission` routing, `phantom_wifi_raw`,
  `phantom_adaptive.at_training_rate()` decimates 20 Hz CSI to the 5 Hz training rate for the
  deployed CSI expert, `phantom_pair.py --rx-cohort/--tx-cohort`, `run_bedroom_live.sh` cohort env vars.

## Phase 3 — CSI-only capability/model study (DONE, run-03)

- `phantom_wifi_study.py` reproduced run-02 exactly; artifacts in `experiments/wifi-research/20261129-run-03/`.
- Verdict: KEEP_DEPLOYED_RF. Deployed RF fusion macro F1 0.773 [0.489, 0.923] on P7.
  No CSI-only candidate met the pre-registered adoption rule (≥ +0.05, CI excluding 0,
  positive all folds, not worse external).
- External Nov-18 cohort (same room): unadapted models ≈ chance (RF 0.187); unsupervised
  per-session normalization helps (logistic_new 0.754, occupancy 0.911 / FPR 0.10) — post-hoc, not adopted.
- Post-hoc hypotheses (not pre-registered): correlation-only RF 0.886, FFT-only 0.833.
- Multi-person: NOT MEASURED. Raw I/Q phase is available for future work.

## Phase 4 — cross-room generalization, original room -> bedroom (DONE, crossroom-01)

- `phantom_wifi_crossroom.py` (+ tests); artifacts in `experiments/wifi-research/20261130-crossroom-01/`.
- Labeled bedroom accuracy: NOT MEASURED (bedroom data unlabeled; trial plan below).
- Distribution shift original-room EMPTY vs bedroom baseline: median |standardized shift| 3.41 std,
  p90 16.99, max 28.32; median KS 0.67. PCA (fit on original EMPTY): bedroom sprawls far outside the cluster.
- Empty-room consistency check (NOT accuracy): 80.1% of bedroom windows exceed the original-room
  EMPTY motion p95; 100% exceed the same-block change threshold -> thresholds do NOT transfer.
  Read as threshold non-transfer, not occupancy (radar weak reference is ~silent for most windows).
- CSI motion index vs radar weak labels (bedroom): Spearman 0.436 (radar1), 0.654 (radar2), n=437.
- Minimal labeled bedroom trial plan: `experiments/wifi-research/20261130-crossroom-01/TRIAL_PLAN.md`
  (empty x2 10 min; seated/standing/walking x2 5 min; lying x2 10 min; entry/exit x3; ~2.5 h;
  participant timestamped log + radar cross-check; CSI at the Phase-2 adopted rate).

## Phase 5 — sensor ablation (DONE, ablation-01)

- `phantom_wifi_ablation.py` (+ 4 tests; 28 pass incl. wifi/adaptive suites);
  artifacts in `experiments/wifi-research/20261129-ablation-01/` (REPORT.md, results.json, figures).
- Fidelity verified: identical 54 test windows/folds as run-02; fused probabilities match run-02's
  stored outputs on 54/54 windows (max |diff| 0.0) for wifi/radar/combined_legacy.
- Main table (macro F1 [95% CI], identical windows):
  - csi_only 0.773 [0.489, 0.923]; radar1_only 1.000; radar2_only 0.943 [0.816, 1.000];
    dual_radar 1.000; csi_radar1 0.886; csi_radar2 0.868; csi_dual_radar (deployed) 1.000;
    full_context 1.000 (context flags fired on 0 windows, identical by design to csi_dual_radar).
- Paired differences (cluster bootstrap): deployed vs csi_only +0.227 [+0.077, +0.511], positive all folds;
  deployed vs dual_radar +0.000 (CSI adds nothing once both radars present — structural on clean data);
  radar1_only alone is perfect; radar2_only is not (−0.057 vs dual); csi_radar1 (0.886) is WORSE than
  radar1_only because blindspot compensation imports CSI's 33% empty-room false-occupied rate.
- Transitions (2 ENTRY_EXIT trials, planned cues): entry/stationary reactions 1.6–4.8 s where genuine;
  EXIT is the weak point everywhere (8.8–17.6 s; csi_only and csi_radar1 never detected one exit).
- Limitations (kept in the report): within-session mechanics, 54 windows from 9 trials, degenerate
  CIs at ceiling; cross-room NOT MEASURED.

## Phase 6 — Studio Wi-Fi Intelligence workspace + mode switch (DONE, verified live)

- New: `phantom_sensing_modes.py` (data-driven mode registry, 9 tests); modified `phantom_app.py`,
  `phantom_app.html`, `phantom_wifi_ui.js`. All evidence values are resolved from results JSON files
  on disk at request time (source path shown next to each value; missing files/fields flagged, never invented).
- Modes: `multimodal` (validated; run-03 deployed-RF evidence + phase8 note), `radar` (validated;
  run-03 cv.rf_deployed F1 0.773 [0.489, 0.923]), `wifi` (experimental; KEEP_DEPLOYED_RF verdict,
  external-cohort numbers, bedroom NOT_MEASURED), `wifi-bedroom` (not-measured; crossroom-01 shift 3.41 std).
- API: `GET /api/state` gains `sensing_modes` (active mode + registry) and `wifi_crossroom`;
  `wifi_research` now pins run-03 explicitly (previously "last results.json", which had silently
  become crossroom-01). `POST /api/sensing-mode {mode}` persists to `<data-dir>/sensing-mode.json`;
  it is ADVISORY ONLY (never touches inference_mode or the live pipeline; test asserts this).
- `/wifi` page: always-visible EXPERIMENTAL banner for CSI-only content, mode switcher with
  validated/experimental/not-measured badges, verdict card, 21-model candidate table from run-03,
  generalization card (external cohort + cross-room NOT MEASURED badge); live CSI panels unchanged.
- Tests: 9 new + 39 existing app/wifi/study/crossroom + 4 ablation all pass; `node --check` OK.
- Verified live 2026-11-29: Studio (REPLAY on the 20 Hz soak) at http://127.0.0.1:8777, tab
  "9. Wi-Fi Intelligence". `GET /api/state` serves all four modes with evidence resolved from
  disk (none missing); `POST /api/sensing_mode` switches, persists, rejects unknown modes, and
  leaves `inference_mode` untouched (verified before/after).
- Screenshots (`capture_wifi_workspace_screenshots.js`): `docs/screenshots/wifi_workspace_default.png`,
  `wifi_workspace_full.png`, `wifi_workspace_mode_wifi.png`, `wifi_workspace_mode_bedroom.png`,
  `wifi_workspace_mode_multimodal.png`.

## Phase 7 — closeout (DONE)

- Unlabeled bedroom collection: 30.6 min sustained 20 Hz soak (above) is the first adopted-rate block.
- Full regression: `python3 -m pytest test_*.py` from the repo root — 347 passed, 0 failed (173 s).
  Note: bare `python3 -m pytest` from the root mis-collects `experiments/*/host-backup/` copies whose
  stale modules shadow the real ones (pre-existing); always pass the root-level `test_*.py` glob.
- App: Studio at http://127.0.0.1:8777, tab "9. Wi-Fi Intelligence"; screenshots in `docs/screenshots/`.
- Remaining participant experiments: `experiments/wifi-research/20261130-crossroom-01/TRIAL_PLAN.md`
  (labeled bedroom trials, ~2.5 h, one participant; run CSI at the adopted 20 Hz rate).
- Git checkpoint: this change set (see commit message for the full inventory).
- Regenerate `experiments/live-physical-benchmark.json` later if needed (hardcoded RF latency/F1
  and unprovenanced Phase8/Pi5 rows were removed in commit 3f5447c).

## Honest assessment (running)

- Deployed RF fusion remains the only validated capability (macro F1 0.773, wide CI).
- CSI-only is EXPERIMENTAL: it did not beat the deployed stack under the pre-registered rule,
  and both distribution shift and threshold non-transfer to the bedroom are measured facts.
- Cross-room labeled accuracy is unknown by construction until the bedroom trial plan is run.
- 20 Hz compact CSI @ 115200 is adopted after a clean 30.6 min soak (loss ≤0.37%, util 0.82);
  10 Hz remains the documented fallback if future soaks degrade (thin 18% link headroom).
