# PHANTOM Wi-Fi handoff (bedroom recovery + Wi-Fi-centric study)

Status: cycle 1 COMPLETE (all seven phases, 2026-11-29); cycle 2 COMPLETE (all thirteen phases,
2026-11-30); cycle 3 COMPLETE (seventeen phases, 2026-11-30); wireless transition IN PROGRESS.
Last updated 2026-11-30.
This document is the persistent handoff for the Wi-Fi-centric PHANTOM effort:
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

## Cycle 2 (2026-11-30, thirteen phases, branch codex/wifi-first-bedroom) — COMPLETE

Scientific synthesis: `experiments/wifi-research/20261130-eval-01/REPORT.md` (read that first).
Commits: 7762289 routing, 052b0c3 workspace/annotation/docs, ddfce34 monitor, 60b79bb adapt-01,
5d48042 csi20-01, e64fbf5 fusion-01, ca5662b improve-01, 9c597ec screenshots, 188f226 eval-01.

- Live operation: collector `phantom_pair.py serve` ->
  `recordings/bedroom/acquisition-20261130T054204Z-live20` (20 Hz adopted cohorts, http 8772);
  Studio LIVE on 8777. Continuous, unlabeled, un-scored unless the operator marks truth.
- Decision routing (Phase 2): real independent engines. `phantom_app` computes wifi-only and
  radar-only predictions per tick on the same points as the fused engine; the "Active decision
  engine" selector (`inference_mode`: wifi/radar/combined, default combined) routes the chosen
  pipeline to tracking/automation/supervisor/history. Decision history (720 ticks) and
  disagreement events (occupancy vs activity, both directions) are recorded and served in
  `/api/state`. Verified live: switching engines changes the actual headline decision.
- Native 20 Hz (Phase 3, csi20-01): I/Q (and thus phase) survives the compact b64 format,
  verified by exact amplitude reproduction; sanitized phase coherence 0.999. The 2.5-10 Hz
  Doppler band is noise on the soak (below the time-shuffled surrogate); 20 Hz buys 50 ms
  timing quantum and unbiased sub-second variance, not spectrum. `phantom_csi20.py` + 14 tests.
- CSI root-cause (Phases 4-5, improve-01): empty-room false-occupied is one drifted block
  (B01), confident whole-block EMPTY->STATIONARY misclassification in correlation/variance
  structure (not amplitude normalization, not borderline votes). Exit lag is causal-window
  dominated; the B03-05 exit is never detected at most settings. Nine variants evaluated under
  the run-03 rule: KEEP_DEPLOYED_RF. Hypotheses registered: H1 corr-only features
  (+0.112, FPR 0.333->0.056), H3/H4 below. `phantom_wifi_improve.py` + 7 tests.
- Fusion (Phase 7, fusion-01): reproduces ablation-01 exactly; all four fusion variants
  NO_CHANGE; deployed adaptive stays default. CSI is wrong on 10/10 disagreement windows
  (confidence <= 0.71; post-hoc tau=0.75 gate observation only). H2 registered:
  confidence-weighted/learned fusion repairs single-radar failure scenarios
  (0.868/0.886 -> 0.981/1.000, FPR -> 0.000) with nominal unchanged, CI includes 0.
  UNKNOWN-never-EMPTY verified for all variants. `phantom_fusion_study.py` + 11 tests.
- Cross-room adaptation (Phase 6, adapt-01): per-room normalization collapses only the
  background-reference group (1.34 -> 0.56 std); var/phase/amp stay room-absolute; per-room
  p95 thresholds drift +0.24 held-out within one session, so periodic operator-confirmed
  empty re-captures are required. Protocol mapped to existing hooks (per-environment profile,
  EmptyReference, per-room thresholds, data-sufficiency-gated retrain).
  `phantom_wifi_adapt.py` + 10 tests. Labeled cross-room accuracy remains NOT_MEASURED.
- Workspace (Phase 8): per-tick CSI signal-quality history (motion index, measured acquisition
  Hz, gap fraction, environmental change) with live timelines; P(occupied)-per-pipeline
  timeline in the comparison section; decision-history occupancy lanes with disagreement marks.
- Annotation (Phase 10): activity-level ground truth (EMPTY/STATIONARY/WALKING, keys E/S/W)
  alongside occupancy marks; occupancy derived; per-pipeline (phase8/tracker/cnn/wifi/radar/
  combined) occupancy AND activity scoring with 5 s settle window; unlabeled decisions
  recorded but unscored. `phantom_live_session.py` + tests.
- Bounded collection (Phase 12): `phantom_monitor.py` daemon (5 min cadence) journals disk
  free / acquisition size / collector+Studio CPU+RSS to `experiments/collection-monitor/`
  (gitignored); warns below 8 GiB free, SIGTERMs the collector only below 2 GiB (safety floor,
  never deletes data, never touches Studio). + 6 tests.
- Feasibility (Phases 9/13): `docs/PHANTOM_WIFI_CAPABILITIES.md` (10 candidate capabilities,
  honest FEASIBLE/EXPERIMENTAL/NOT FEASIBLE verdicts; multi-link and breathing protocols),
  `docs/PHANTOM_PI5_COMPATIBILITY.md` (stdlib+numpy/scipy/sklearn only; Mac-measured costs,
  clearly labeled Pi estimates, no physical Pi validation claimed).
- Screenshots: `docs/screenshots/cycle2_{command_center,wifi_workspace,wifi_signal_quality}.png`.

## Cycle 3 (2026-11-30, seventeen phases, same branch) — COMPLETE

Directive: extract substantially more Wi-Fi intelligence; Wi-Fi is the primary research
contribution. Autonomous overnight work under explicit prohibitions (no assuming the room is
empty, no auto-labeling, no empty-room calibration, no health/sleep inference, no audio, no
physical interventions, no data deletion, no firmware changes). Live acquisitions stayed
UNLABELED; all analysis used the permitted soak (`acquisition-20261130T032309Z-sustained-20hz`)
and the legacy 5 Hz labeled session. The adoption rule (>= +0.05 macro F1, CI excluding 0,
positive all folds) held everywhere; **deployed models, fusion, tracker and firmware are
unchanged**. Running ledger: `experiments/wifi-research/LEDGER.md`.

Commits: 8db7731 monitor budget + detached relaunch, 39ac831 spatial, db1d9f2 datasets,
031255c periodic + protocol, 8c236be corr-01, 41ddc8c temporal-01, f8e0d6d sigproc-01,
12a14a5/ca6276e workspace panels, d6338f0 novelty, ea428a3 Pi 5 bench, f154490 fusion quality,
9c7b07a stationary + invariant, e0e24c2 Phase 7 decision, cb89455 envintel-01.

- Representation screen (sigproc-01, `phantom_csi_reps.py`, 34 tests): 18 representations
  scored on stability/retention/environmental inflation. Gain normalization is mandatory;
  pca_residual is the best stability/retention trade (d' 10.8, inflation 1.4x); phase reps
  retain motion best (d' 11.3-11.5) but inflate 13-40x across environments (secondary only);
  CUSUM is not a motion detector; ICA/BOCPD excluded with reasons.
- Periodic-motion pipeline (periodic-01, `phantom_periodic.py`, 15 tests): autocorrelation-
  corroborated spectral candidate detector with quality/motion/agreement gates. Synthetic
  detection 1.000 @ +6 dB, 0/120 false alarms; **0/121 candidates on the real 30.6 min soak**
  (data property, injection-verified). Breathing validation (E7) blocked on participation.
- Correlation mechanism (corr-01, `phantom_corr_study.py`, 8 tests): the corr-only win is
  directional protection — B01 drift moves motion_index DOWN, away from occupied; exactly
  gain-invariant, 6/7 permutation-invariant. Calibration: corr-only ECE 0.053 vs deployed
  0.103 (feeds fusionq-01).
- Temporal reasoning (temporal-01, `phantom_temporal_study.py`, 15 tests): 13.6 s exits are
  causal-window + posterior-decay dominated (tracker dwell 0 s); a faster path inherits the
  B01 drift (0.31-0.35 empty occupied fraction), so fast/slow coexistence is answered NO;
  KEEP_DEPLOYED_TRACKER.
- Stationary presence (stationary-01, `phantom_stationary.py`, 15 tests): five pre-declared
  candidates (subtle-channel RFs, Bayesian filter, 2-state HMM, adaptive threshold) on the
  identical 54 held-out windows scored once — ALL fail the adoption rule vs deployed;
  Bayes/HMM significantly worse. B01 error windows sit 3.4-4.3 robust-z BELOW training empty,
  corroborating corr-01's directional-protection mechanism from a second angle.
- Environment-invariant representations (invariant-01, `phantom_invariant.py`, 15 tests):
  ratio == deployed gain normalization exactly; rank_source is the strongest source-only
  shift reducer (3.41->1.19) but saturates motion (rejected); temporal_diff is the best
  source-only motion-preserving reducer (3.41->1.51, sign-inverted index); coral_source
  EXPLODES the shift (honest negative); per-room variants are recalibration, not invariance;
  the phase-group shift is irreducible without labels (physical multipath difference).
- Self-supervised learning (Phase 7): REJECTED with justification (invariant-01 S6) — ~50
  effective independent samples, no label-free way to verify motion retention. Revisit with
  labeled bedroom data.
- Environmental intelligence (envintel-01, `phantom_env_intel.py`, 53 tests): 7 label-free
  change detectors calibrated to a 1 FA/hr budget; synthetic typing 6/6; CUSUM-covariance
  fastest at 0 FA/hr; documented blind spots by construction; soak inventory = 9 candidates,
  all in the opening 10 min structured episode; actionable types mapped to deployed
  CSI_SHIFT / hardware-fault / recalibration semantics. Mechanism-agnostic; never person
  claims.
- Workspace (Phase 13, commit 12a14a5): live sanitized-phase heatmap (server-side decode from
  journal payloads, wrapped ±π, 1 s coherence indicator; 599/599 packets on real data,
  coherence 0.998-0.999 live) and a live candidate periodic-component panel (correctly NO
  CANDIDATE on real data) — both EXPERIMENTAL-labeled, decision path untouched.
- Fusion quality (fusionq-01, `phantom_fusionq.py`, 10 tests): isotonic calibrator on
  training-fold out-of-fold predictions (ECE 0.103 -> 0.016, in-sample sanity only), served
  advisory-only in `/api/state` (`p_occupied_calibrated`, `fusion_quality` block with
  trailing 30-min disagreement stats); decisions bit-identical with/without the artifact.
- Pi 5 readiness (pi5bench-01, `phantom_pi5_bench.py`, 5 tests): worst representation 3.3 ms,
  diagnostics refresh 123 ms, full decision tick 36 ms Mac-measured -> ESTIMATE 180-290 ms on
  Pi 5; the 0.4 s decision-hop budget holds. `docs/PHANTOM_PI5_COMPATIBILITY.md` section 6.
- Literature/novelty (Phase 16, `docs/PHANTOM_RESEARCH_COMPARISON.md`): 13-capability
  comparison vs WiSee/CARM/PhaseBeat/Widar/SpotFi/ESP32 ecosystem (48 references, one flagged
  unverified). Defensible contributions: 20 Hz complex-CSI ESP32 transport engineering with a
  measured reliability envelope; live cross-modal disagreement monitoring; open evidence-
  linked Studio; honest pre-registered methodology including rejected variants; a quantified
  cross-environment failure instance. Top gap: disagreement-as-sensor-health.
- Feasibility/protocol docs: `docs/PHANTOM_WIFI_SPATIAL.md` (link-crossing PLAUSIBLE = H5;
  coordinates/multi-person NOT FEASIBLE on one link; 3-RX upgrade ~$30-45),
  `docs/PHANTOM_PUBLIC_CSI_DATASETS.md` (no public dataset matches ESP32 1x1/56 HT-LTF/20 Hz
  I/Q; pretrain->adapt weak-negative), `docs/PHANTOM_WIFI_VALIDATION_PROTOCOL.md` (E1-E8,
  ~2 h, A/B session split; E4 uses measured link-crossing).
- Full suite at closeout: 581 passed, 8 subtests (270 s).
- Labeled cross-room accuracy remains NOT_MEASURED; breathing remains unvalidated; the next
  gate is unchanged: run `docs/PHANTOM_WIFI_VALIDATION_PROTOCOL.md` / TRIAL_PLAN with a
  participant.

## Wireless transition (2026-11-30, seven-phase directive) — IN PROGRESS

Objective: remove the USB data connections; distribute nodes through the apartment with all
telemetry over Wi-Fi, while preserving the dedicated CSI sensing link. Governing docs:
`docs/PHANTOM_WIRELESS_ARCHITECTURE.md` (audit, coexistence, channel plan),
`docs/PHANTOM_CSI_INTEGRITY.md` (invariants + acceptance thresholds),
`docs/PHANTOM_DISTRIBUTED_ARCHITECTURE.md` (multi-node design),
`docs/PHANTOM_WIRELESS_FIRMWARE.md` (firmware design + user physical steps).

- Phase 1 audit + preservation (DONE, d0883ad): full data-plane documentation; current-firmware
  recovery checkpoint `backups/bedroom-wireless-transition-20261130/` (gitignored); older
  checkpoint hashes re-verified; fresh baseline (CSI 19.87-19.96/s, gaps 0.2-0.7%, radar/aux
  10.00/s, coherence 0.998-0.999).
- Phase 2 telemetry protocol (DONE, bbd955b): PHW1 UDP datagrams (magic/version/node MAC/
  payload seq/device µs/records + 12-byte HMAC-SHA256, PSK from env PHANTOM_SENSOR_KEY only,
  fail-closed); UDP chosen over TCP/MQTT (measurable loss, no retransmit bursts);
  `phantom_wireless.py` + 18 tests. Line records stay byte-identical to the UART formats.
- Phase 3 CSI integrity (DONE, 9289833): six invariants (dedicated ESP-NOW link, MAC filter
  first, record content, non-blocking callback with visible drops, channel unity, pacing),
  forbidden list, A/B acceptance thresholds, bench checklist.
- Phase 4 wireless collector (DONE, 7527040 + d6a3b56): `route_line` extraction (serial
  bit-identical), `WirelessCommission` over UDP with `wireless_receipt` events, ClockOffset
  estimation, health/gap events, `--tx-source/--rx-source serial:|udp:` in phantom_pair
  (backward compatible), PHANTOM_NODE_HEALTH routing; 211 regression tests green.
- Phase 5 acceptance harness (DONE groundwork, dc9cc82): `phantom_ab_validation.py`
  implements the thresholds; control arm measured on the 30.6 min soak (19.955 pkt/s, gaps
  0.226%, 0 CRC failures, coherence 0.9982). Physical A/B run pending firmware deployment.
- Phase 6 distributed design (DONE, 98e9951): broadcast property (1 TX = N-1 links free),
  TDMA for multi-TX, quality-gated per-link fusion, per-room calibration, Pi 5 budget.
- Phase 7 Studio nodes UI (DONE, 06ee459): read-only "Sensor nodes · EXPERIMENTAL" card on the
  command center (per-node transport/status/rates/gap%/health/latency, CSI links sub-table,
  room_layout.json surfaced when present); 7 tests; live on 8777 after restart (serial
  transport, wireless fields null until firmware).
- Firmware `wireless-telemetry-v1` (DONE, 2c039a7; review PASSED): tx/rx trees forked from
  deployed. Reviewed line-by-line against the six invariants: CSI callback byte-identical
  (both trees), TX pacing loop byte-identical, MAC filter first, all telemetry queued from
  writer tasks below CSI priority (never the callback), channel forced to 11 with STA scan
  restricted to 11 (channel unity; AP must be on ch 11 or association refuses, sensing never
  moves), WIFI_PS_NONE, fail-open association-less without NVS creds (deployed behavior),
  watchdog backoff 1/2/5/10/30 s never reboots/erases. Wire format matches phantom_wireless
  exactly (24-byte little-endian header, newline-joined payload, HMAC-SHA256 truncated to 12).
  Known asymmetry: firmware PSK loader does not strip ':'/spaces like key_from_env; provision
  plain hex in NVS (fails closed as bad tags otherwise). Independent rebuild from clean dirs
  succeeded (tx 823328 B, rx 847472 B; +120 B vs worker's metadata difference, both fit).
- Simulated-node E2E validation (DONE, 630454a + verdict 57e39a4): the real 30.6-min soak
  serial.bin (radar2) replayed over PHW1 UDP into WirelessCommission reproduces the serial
  journal EXACTLY: 36,611 CSI + 18,348 radar + 18,347 aux records, 0 mismatches, receiver 0
  gaps/dups/bad tags, 18,310 datagrams at ~1k/s loopback. Wireless data plane is lossless and
  semantics-preserving vs serial.
- Network compatibility (DONE, a825706): measured facts (laptop 5 GHz ch 132, DHCP /26,
  crowded 2.4 GHz), channel-unity decision tree, client-isolation flagged for the empirical
  test at deployment, NVS-static-IP v1 + mDNS upgrade path, Pi 5 hostapd fallback.
- Toolchain ready (636f344): IDF 5.4.2 env rebuilt, cmake/ninja installed, both deployed
  projects rebuild cleanly; wireless-telemetry-v1 rebuild verified independently (see above).
- Regression: full suite 630 passed + 8 subtests (2026-11-30, includes wireless/replay/nodes).
- Recovery checkpoints re-verified MATCH (bedroom-wireless-transition-20261130).
- NOT DONE: physical wireless A/B (phantom_ab_validation thresholds ready), firmware flash,
  deployment notice to the user with the physical steps (channel decision, one-time USB NVS
  provisioning incl. collector_ip/port alignment + plain-hex PSK, node placement, empirical
  client-isolation test, verify-wireless-before-USB-disconnect order).

## Honest assessment (running)

- Deployed RF fusion remains the only validated capability (macro F1 0.773, wide CI); cycle 2
  re-confirmed KEEP_DEPLOYED_RF against nine CSI variants and kept the deployed adaptive fusion
  against four fusion variants.
- CSI-only is EXPERIMENTAL: it did not beat the deployed stack under the pre-registered rule,
  both distribution shift and threshold non-transfer to the bedroom are measured facts, and its
  empty-room failure is now attributed (whole-block correlation/variance drift, not gain
  normalization) — fixable in principle (H1) but unproven on new data.
- Cross-room labeled accuracy is unknown by construction until the bedroom trial plan is run.
- 20 Hz compact CSI @ 115200 is adopted after a clean 30.6 min soak (loss ≤0.37%, util 0.82);
  10 Hz remains the documented fallback if future soaks degrade (thin 18% link headroom).
  Native 20 Hz buys timing resolution, not Doppler spectrum (surrogate-tested); phase is
  available in practice (I/Q preserved, coherence 0.999) for future breathing work (H4).
- Next data gates: labeled bedroom trials (TRIAL_PLAN.md, ~2.5 h, one participant) unlock H1/H2
  and cross-room accuracy; labeled fast-motion and breathing protocols unlock H3/H4.
- Cycle 3 narrowed the search space honestly: every model-side candidate (5 stationary, 9
  improve-01, 4 fusion, invariance transforms) failed the pre-registered rule, so the deployed
  stack stands not for lack of alternatives tried but because alternatives were tried and
  measured. The extractable-without-labels Wi-Fi intelligence is now in the workspace (phase
  stability, periodic candidates, environmental change types, calibrated confidence,
  disagreement health) — all advisory, none deployed.
