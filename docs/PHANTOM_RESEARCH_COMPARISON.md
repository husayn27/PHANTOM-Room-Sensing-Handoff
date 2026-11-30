# PHANTOM research comparison: what the literature already does, and where PHANTOM could contribute

Date: 2026-11-30 (cycle 3, Phase 16). Status: DESK RESEARCH. Web sources only;
no serial access, no PHANTOM recordings re-analyzed, nothing committed by this document.
Scope: algorithmic/systems literature for Wi-Fi sensing and Wi-Fi+radar fusion, and the
novelty argument for PHANTOM. Deliberately NOT covered here: public CSI datasets (see
`docs/PHANTOM_PUBLIC_CSI_DATASETS.md`) and single-link spatial feasibility (see
`docs/PHANTOM_WIFI_SPATIAL.md`); this document cites both instead of duplicating them.

Honesty frame used throughout (matches the handoff):
- (a) ESTABLISHED — demonstrated in the published literature (cited).
- (b) PHANTOM VALIDATED — implemented AND measured on this hardware, with an internal
  artifact reference.
- (c) PHANTOM EXPERIMENTAL — implemented or instrumented, but not validated to a
  defensible standard.
- (d) GAP — not feasible on current hardware / not measured.

PHANTOM reference configuration (facts from `docs/PHANTOM_WIFI_CAPABILITIES.md` and
`PHANTOM_WIFI_HANDOFF.md`): two ESP32 nodes, single antenna each, one 2.4 GHz TX-RX link,
56 HT-LTF subcarriers, complex I/Q preserved end-to-end at 20 Hz (compact b64 @ 115200,
adopted after a 30.6 min soak with 0.13-0.37% loss and 0 corruption), deployed features
at 5 Hz, RandomForest experts + rule-based adaptive fusion with two LD2410C-class mmWave
radars and aux sensors, live Studio app with per-tick multi-engine decision routing and
disagreement logging.

## 1. What the literature has already accomplished (condensed)

### 1.1 Foundational device-free Wi-Fi sensing (2013-2017)

- WiSee (Pu et al., MobiCom 2013) — whole-home gesture recognition from Doppler shifts in
  OFDM; required USRP-class hardware [R1].
- E-eyes (Wang et al., MobiCom 2014) — device-free everyday-activity recognition with
  COTS Wi-Fi (RSSI/CSI profiles) [R2].
- WiHear (Wang et al., MobiCom 2014) — lip/mouth-motion reading from CSI with directional
  antennas [R3].
- CARM (Wang et al., MobiCom 2015) — first explicit CSI-speed/activity correlation model;
  PCA + DWT denoising, Doppler spectrum features [R4].
- WiFall (Wang et al., IEEE TMC 2016) and RT-Fall (Wang et al., IEEE IoT-J 2017) —
  device-free fall detection with COTS 802.11n; real-time amplitude+phase segmentation
  [R5, R6].
- WiKey (Ali et al., MobiCom 2015) — keystroke inference from CSI waveform shapes [R7].
- WiGest family (Abdelnasser et al., UbiComp 2015) — gesture recognition; the RSSI-based
  branch is notable here because it runs on plain Wi-Fi without CSI extraction [R8].

Established: occupancy, coarse/fine activity recognition, falls, gestures, and keystrokes
are all solved problems on Intel 5300 / Atheros hardware with antenna arrays and
100-1000 Hz sampling, typically in-room, in-session.

### 1.2 Respiration and sleep

- PhaseBeat (Wang, Yang, Mao, ICDCS 2017) — breathing and heart rate from CSI *phase
  difference across antennas* on commodity 802.11n; explicitly multi-antenna [R9].
- TensorBeat (Wang et al., ACM TIST 2017) — multi-person breathing rates via tensor
  decomposition of CSI phase-difference tensors; MIMO required [R10].
- FarSense (Zhang et al., IMWUT/UbiComp 2019) — CSI *ratio* method (division across two
  antennas) that removes common-mode phase offsets and pushes respiration sensing range;
  again needs >= 2 RX antennas [R11].
- BreathListener (Guo et al., IMWUT/UbiComp 2019) — fine-grained in-vehicle breathing;
  amplitude-dominant processing [R12].
- UbiBreathe (Abdelnasser et al., PerCom 2015) — RSSI-only breathing estimation, LOS
  constraint [R13].
- WiSleep (Mammen et al., IMWUT 2021) — passive sleep-duration inference at scale [R14].
- ESP32-specific: MDPI Applied Sciences 2024 demonstrated sleep respiratory-rate
  monitoring with two ESP32s (one TX, one RX, external antennas) — the closest published
  analog to PHANTOM's breathing ambition on identical silicon [R15].

Established: contactless breathing on commodity Wi-Fi is mature, but the robust methods
(PhaseBeat/TensorBeat/FarSense family) are phase- or ratio-based and require multi-antenna
receivers. Single-antenna ESP32 breathing exists in exactly one peer-reviewed
demonstration [R15] and remains thin literature.

### 1.3 Localization and tracking

- ArrayTrack (Xiong & Jamieson, NSDI 2013) — AoA with 8-antenna APs [R16].
- SpotFi (Kotaru et al., MobiCom 2015) — super-resolution AoA on 3-antenna Intel 5300
  [R17].
- Chronos (Vasisht et al., NSDI 2016) — decimeter ToF via band stitching [R18].
- Widar (Qian et al., MobiHoc 2017) — decimeter passive tracking from velocity estimation
  at link level [R19]; Widar2.0 (Qian et al., NSDI 2019) — single-link passive tracking
  using Doppler+AoA on commodity NICs [R20]; Widar3.0 (Zheng et al., MobiSys 2019; TPAMI
  2021) — zero-effort cross-domain gesture recognition via the body-coordinate velocity
  profile (BVP) [R21].
- IndoTrack (Li et al., IMWUT 2017) — 35 cm median tracking, Doppler+AoA, multi-link
  [R22].
- D-Watch (Ai et al., INFOCOM 2017; IEEE/ACM ToN 2019) — embraces "bad" multipaths for
  device-free localization; needs array + commodity-NIC CSI [R23].
- Fusang (Qian et al., NSDI 2018) — listed by the commissioning task; device-free
  tracking work from the Tsinghua/UMass line. NOTE: the exact title/venue could not be
  verified in this desk pass; verify before external citation [R24].
- Fresnel-zone modeling (Wu/Zhang et al., IEEE TMC 2017-2019; reviewed in
  link.springer.com 2021) — the analytical basis for position-dependent CSI sensitivity
  on a single link [R25].

Established: every localization result above uses antenna arrays, multiple links, or
wideband/multiband sounding. PHANTOM's single link, single antenna per node, 20 MHz
bandwidth rules all of this out; `docs/PHANTOM_WIFI_SPATIAL.md` already documents the
negative result and the one plausible spatial capability (binary link-crossing events).

### 1.4 ESP32 ecosystem (the most relevant novelty axis)

- ESP32-CSI-Tool (Hernandez & Bulut, WiNTECH 2019 demo; toolkit site; IEEE COMST 2023
  edge-sensing survey) — the reference open ESP32 CSI extractor; active and passive modes;
  used by dozens of downstream studies [R26, R27].
- Wi-ESP (Khan et al., CIT 2020) — open device-free Wi-Fi sensing toolkit built on ESP32,
  targeting exactly the low-cost-replication gap [R28].
- ESPectre (Pace, open source, 2023-2025) — ESP32 CSI motion detection (amplitude
  turbulence), ESPHome/Home Assistant integration; demonstrates that hobbyist-grade
  ESP32 motion sensing is a live, practical ecosystem, not just academic [R29].
- ESP32 sleep respiration [R15] (above).
- CSI-Bench (2025) — multi-task CSI benchmark collected on edge IoT devices (ESP32-S3
  among them) with varying MIMO configs; evidence that the field now benchmarks *on*
  low-cost silicon [R30].
- Tools and methods review (MDPI Sensors 2025) — embedded Wi-Fi sensing implementations
  survey, ESP32 prominent [R31].

What is NOT in the ESP32 literature (to our search): a sustained-reliability rate study
(packet-loss/latency envelope of ESP32 CSI over UART, with adoption decisions), an I/Q-
preserving transport with measured phase coherence, or any ESP32 system co-located with a
second sensing modality running *live cross-modal disagreement monitoring*. Most ESP32
papers report accuracy on collected datasets; almost none report transport-level
reliability engineering or continuous live operation.

### 1.5 Cross-environment adaptation (condensed)

- EI (Jiang et al., MobiCom 2018) — adversarial removal of environment/location
  information for environment-independent activity recognition [R32].
- Widar3.0 BVP [R21] — domain-invariant velocity-profile features, the canonical
  model-based answer to cross-domain Wi-Fi sensing.
- Generalizability survey (arXiv 2503.08008, 2025; >200 techniques: domain adaptation,
  adversarial, meta-learning, test-time adaptation, data generation) — the field-wide
  consensus is that cross-environment generalization is THE open problem; no method is
  dominant and most are evaluated on Intel-5300 datasets [R33].
- DATTA (arXiv 2411.13284, 2024) — domain-adversarial test-time adaptation [R34];
  Mean-Teacher cross-domain HAR (2023) [R35]; adversarial cross-user work (PLOS ONE 2024)
  [R36].

PHANTOM's measured position in this landscape: cross-room distribution shift (median
3.41 std), threshold non-transfer (80-100% of bedroom windows flagged), unadapted
external-cohort collapse (F1 0.187) are all *consistent with the surveyed literature* —
PHANTOM is a clean, honest instance of the known failure mode, not an exception.

### 1.6 Wi-Fi + mmWave fusion and cross-modal monitoring (condensed)

- Dahal et al. (RadarConf 2022) — direct comparison of Wi-Fi CSI vs mmWave radar for HAR
  on matched activities; radar stronger on fine motion, CSI competitive on gross motion;
  argues for complementarity [R37].
- COMST 2024 multi-modal mmWave fusion review [R38]; ICLR 2025 multimodal human sensing
  [R39]; neuro-symbolic Wi-Fi/passive-radar fusion (arXiv 2407.04734, 2024) [R40].
- What exists: fusion for *accuracy* (stacking features from Wi-Fi + radar + vision/IMU).
  What we did NOT find: a low-cost ESP32-CSI + dual-mmWave stack where the second
  modality runs as a *live health monitor* — per-tick independent inference on both
  modalities, timestamped disagreement event logging, and disagreement used as a
  sensor-failure/degradation signal (PHANTOM's decision routing + disagreement lanes,
  cycle 2). Fusion-for-robustness/self-diagnosis on commodity hardware is thin in the
  literature; the nearest concepts are fault-tolerant sensor fusion and uncertainty-aware
  late fusion, not this operational pattern.

### 1.7 Tooling (condensed)

Linux 802.11n CSI Tool (Halperin et al., SIGCOMM CCR 2011) [R41]; Atheros CSI Tool
(Xie et al., Internetware 2015) [R42]; Nexmon CSI (Gringoli et al., WiNTECH 2019) [R43];
PicoScenes (Jiang et al., WiNTECH 2021) [R44]; ESP32-CSI-Tool [R26]; parsers CSIKit and
csiread (multi-format incl. ESP32) [R45, R46]. Dataset-generation: diffusion-based CSI
synthesis is an active 2024-2025 direction (Generative-AI-for-wireless survey
[R47]; wireless-foundation-model survey arXiv 2509.15258 [R48]); a specific "Wi-Diff"
paper was named in the task but could not be verified in this pass — treat as
unverified until the primary source is located.

## 2. Section A — capability comparison table

Legend: E = established in cited literature; V = PHANTOM validated (artifact cited);
X = PHANTOM experimental/instrumented but unvalidated; — = not feasible / not measured.

| Capability | WiSee/E-eyes/CARM era | Respiration systems (PhaseBeat/TensorBeat/FarSense) | Localization (SpotFi/Widar/IndoTrack) | ESP32 ecosystem (CSI-Tool/Wi-ESP/ESPectre/[R15]) | PHANTOM |
|---|---|---|---|---|---|
| Occupancy detection | E (E-eyes, CARM) | E (side effect) | E | E (ESPectre, no published accuracy) | V — CSI-only macro F1 0.773 [0.489, 0.923] within-session; fused 1.000 (`experiments/wifi-research/20261129-ablation-01/REPORT.md`) |
| Stationary presence | E (WiFall-era "no motion" classes) | E (respiration implies presence) | E | X-ish (ESPectre: motion only, not stationary) | V — STATIONARY recall 0.67 (weak class; ablation-01) |
| Activity recognition (3+ classes) | E (CARM, 100-1000 Hz, arrays) | — | — | X (dataset studies, no live deployment) | V — EMPTY/STATIONARY/WALKING, within-session only (run-03) |
| Breathing rate | — | E (multi-antenna phase/ratio methods); 1 ESP32 result [R15] | — | E once [R15] | X — in-Nyquist, I/Q preserved (csi20-01 coherence 0.999), SNR unmeasured; protocol written (`docs/PHANTOM_WIFI_CAPABILITIES.md` sec. 9) |
| Localization/tracking | — | — | E (arrays/multi-link; 35 cm median) | — | — NOT FEASIBLE (single link, `docs/PHANTOM_WIFI_SPATIAL.md`) |
| Multi-person | — | E (TensorBeat, multi-antenna) | E (multi-link) | — | — NOT MEASURED, no mechanism on 1 link |
| Cross-environment adaptation | E attempted (EI, Widar3.0 BVP; open problem) | — | E attempted | rare | X — shift and threshold non-transfer MEASURED (crossroom-01, adapt-01); per-room normalization implemented, accuracy NOT_MEASURED |
| Edge real-time inference | E (RT-Fall, on-laptop) | E | E (IndoTrack) | E (ESPectre on-device) | V — live fused inference + routing in Studio; collector ~6.6% core, Studio ~43% core over 30.6 min soak (`rate-study-04-sustained-20hz/results.json`) |
| Open interactive platform (live UI, replays, evidence-linked) | — (Widar3.0 dataset portal is static) | — | — | X (ESPectre app is a sensor, not a research platform) | V — Studio: live multi-engine routing, decision history, disagreement lanes, mode registry with per-value artifact provenance (handoff cycle 2, Phase 6/8) |
| Wi-Fi + radar fusion | — | — | — | — | V — deployed adaptive fusion; fused 1.000 vs CSI-only 0.773, delta +0.227 [+0.077, +0.511] (ablation-01); 4 fusion variants studied (fusion-01) |
| Sensor-failure resilience (degradation behavior) | — | — | — | — | V (bounded) — synthetic degradations studied; UNKNOWN-never-EMPTY invariant verified (fusion-01) |
| Cross-modal disagreement monitoring (live health of the stack) | — | — | — | — | V (instrumentation) / X (as a validated diagnostic) — per-tick independent wifi/radar engines, timestamped disagreement events served live (handoff cycle 2, Phase 2/8); CSI wrong 10/10 on measured disagreement windows (fusion-01) |
| Cost tier | $500-$3k (USRP/NIC + PC) | $500-$3k | $500-$3k | ~$10-$30 (ESP32) | ~$30-$50 (2x ESP32 + 2x LD2410C-class radar), ESTIMATE |

## 3. Section B — defensible contributions

### Can claim TODAY (with internal evidence)

1. **An ESP32-native 20 Hz complex-CSI pipeline with end-to-end I/Q preservation and a
   measured reliability envelope.** Rate study across encodings/bauds; adoption decision;
   30.6 min soak (loss 0.13-0.37%, 0 corruption, p99 excess latency 3.1-7.6 ms, link
   utilization 0.82); sanitized phase coherence 0.999; surrogate-tested finding that
   20 Hz buys timing (50 ms quantum) not Doppler spectrum. Artifacts:
   `experiments/wifi-research/rate-study-0{1..4}-*/`, `20261130-csi20-01/REPORT.md`.
   The ESP32 literature reports capabilities; essentially none report this
   transport-reliability engineering.
2. **A low-cost dual-modality (ESP32 CSI + 2x mmWave) stack with live cross-modal
   disagreement monitoring**: per-tick independent wifi-only and radar-only inference on
   identical inputs, an "active decision engine" router, 720-tick decision history, and
   timestamped disagreement events surfaced in a live app. This operational pattern
   (fusion for stack-health, not just accuracy) is thin in the published record.
   Artifact: handoff cycle 2 Phase 2/8; `20261130-eval-01/REPORT.md` sec. 3.
3. **An open, evidence-linked interactive experimentation platform**: Studio resolves
   every displayed evidence value from on-disk results JSON with source paths, badge
   system (validated/experimental/not-measured), screenshots; replay + live modes.
   Artifact: handoff cycle 1 Phase 6, cycle 2 Phase 8; `docs/screenshots/`.
4. **Honest within-session evaluation methodology with pre-registered adoption rules**:
   two full adoption attempts (9 CSI variants, 4 fusion variants) run under an explicit
   rule (gain >= +0.05, CI excluding 0, positive all folds), both correctly resulting in
   KEEP_DEPLOYED; negative results and root causes published internally (improve-01,
   fusion-01, eval-01). Reproducible negative-result discipline at this price point is
   itself a contribution relative to accuracy-only ESP32 papers.
5. **A measured, quantified instance of the cross-environment failure mode on ESP32**
   (shift 3.41 std, threshold non-transfer, unadapted F1 0.187; per-room normalization
   behavior mapped in adapt-01) — a useful low-cost datapoint for the generalizability
   literature [R33], if the labeled bedroom trial plan is completed.

### Cannot claim (would be fabrication or unsupported)

- Any novel sensing *algorithm* or SOTA accuracy (all models are off-the-shelf RF/
  logistic/CNN; none beat deployed RF under the pre-registered rule).
- Validated breathing/heart-rate (protocol written; SNR unmeasured; single-antenna
  phase is per-packet sanitized only).
- Cross-room or cross-session generalization (explicitly measured NOT to hold; labeled
  bedroom accuracy NOT_MEASURED).
- Localization, zone classification, direction of motion, multi-person
  (single-link physics; see `docs/PHANTOM_WIFI_SPATIAL.md`).
- Fall/gesture detection (2.5-10 Hz band shown to be noise on the soak; no labeled
  fast-motion data).
- Wi-Fi sensing itself, ESP32 CSI extraction, or Wi-Fi+radar fusion as novel ideas
  (all established; sections 1.1, 1.4, 1.6).

## 4. Section C — gap map: top-5 research directions for THIS hardware

Ranked by (feasibility on ESP32 20 Hz, literature headroom, PHANTOM infrastructure
advantage). Score: High/Med/Low per axis.

1. **Cross-modal disagreement as a live sensor-health signal.** Feasibility: HIGH
   (instrumentation already live; zero new hardware). Headroom: HIGH (fusion-for-accuracy
   is common; fusion-as-stack-monitor on commodity hardware is thin). Infrastructure:
   HIGH (decision routing, disagreement lanes, journal all exist). Next gate: define
   disagreement-rate baselines and run the labeled bedroom trial plan so disagreement
   events can be scored, not just logged.
2. **ESP32 transport/reliability characterization as a citable artifact.** Feasibility:
   HIGH (already done; needs only write-up + one 10 Hz fallback soak for the envelope).
   Headroom: MED-HIGH (the ESP32 literature lacks rate/loss/latency envelopes; CSI-Bench
   era makes device-level characterization timely). Infrastructure: HIGH (rate-study
   tooling + soak harness exist).
3. **Single-antenna breathing validation with preserved I/Q.** Feasibility: MED (in-
   Nyquist; phase coherence 0.999 measured; SNR at stationary person unmeasured — the
   whole risk). Headroom: MED (single-antenna ESP32 respiration has essentially one
   peer-reviewed result [R15]; a careful positive OR negative result with a reference
   instrument is publishable-scale evidence). Infrastructure: MED (protocol written,
   capabilities doc sec. 9; needs a reference sensor session).
4. **Quantified cross-room adaptation on low-cost silicon (finish crossroom/adapt line).**
   Feasibility: MED-HIGH (trial plan ~2.5 h, one participant). Headroom: MED (domain
   adaptation is crowded, but ESP32-native cross-room measurements with pre-registered
   rules are rare; contributes to [R33]'s evidence base rather than competing with BVP).
   Infrastructure: HIGH (per-room normalization hooks, EmptyReference, thresholds all
   implemented and characterized in adapt-01).
5. **Blind-cell / out-of-cone motion coverage experiment (CSI where radar cannot see).**
   Feasibility: HIGH (scripted positions via `phantom_spatial.py`; radar as negative
   reference). Headroom: MED (complementary-coverage argument echoes [R37]; a measured
   positive on $30 hardware is a nice demonstration, not a new method). Infrastructure:
   MED-HIGH (disagreement logging already captures the needed events).

Explicitly de-prioritized (gap, not direction): localization/tracking, multi-person,
gestures/falls, cross-domain SOTA — each blocked by hardware physics or by crowded
literature with no ESP32-specific angle.

## 5. Section D — references

Foundational:
- [R1] Pu, Gupta, Gollakota, Patel. "Whole-Home Gesture Recognition Using Wireless
  Signals" (WiSee), ACM MobiCom 2013. https://dl.acm.org/doi/10.1145/2486001.2486036
- [R2] Wang et al. "E-eyes: Device-free Location-oriented Activity Identification Using
  Fine-grained WiFi Signatures", MobiCom 2014. https://dl.acm.org/doi/10.1145/2639108.2639143
- [R3] Wang et al. "WiHear: Device-free Speech Inference Using Wireless Signals",
  MobiCom 2014. https://dl.acm.org/doi/10.1145/2639108.2639119
- [R4] Wang et al. "Understanding and Modeling of WiFi Signal Based Human Activity
  Recognition" (CARM), MobiCom 2015. https://dl.acm.org/doi/10.1145/2789168.2790093
- [R5] Wang et al. "WiFall: Device-Free Fall Detection by Wireless Networks", IEEE TMC
  2016. https://dl.acm.org/doi/abs/10.1109/tmc.2016.2557792
- [R6] Wang et al. "RT-Fall: A Real-time and Contactless Fall Detection System with
  Commodity WiFi Devices", IEEE IoT Journal 2017. https://www.researchgate.net/publication/301599597
- [R7] Ali et al. "WiKey: Keystroke Recognition Using WiFi Signals", MobiCom 2015.
  https://dl.acm.org/doi/10.1145/2789168.2790109
- [R8] Abdelnasser, Youssef, Harras. "WiGest: A Ubiquitous WiFi-based Gesture
  Recognition System", UbiComp 2015. https://dl.acm.org/doi/10.1145/2800835.2804401

Respiration/sleep:
- [R9] Wang, Yang, Mao. "PhaseBeat: Exploiting CSI Phase Data for Vital Sign Monitoring
  with Commodity WiFi Devices", ICDCS 2017. DOI 10.1109/ICDCS.2017.206;
  https://par.nsf.gov/servlets/purl/10055601
- [R10] Wang et al. "TensorBeat: Tensor Decomposition for Monitoring Multi-Person
  Breathing Beats with Commodity WiFi", ACM TIST 2017.
  https://www.eng.auburn.edu/~szm0001/papers/TIST-2017.pdf
- [R11] Zhang et al. "FarSense: Pushing the Range Limit of WiFi-based Respiration
  Sensing with CSI Ratio of Two Antennas", IMWUT/UbiComp 2019.
  https://dl.acm.org/doi/10.1145/3351279
- [R12] Guo et al. "BreathListener: Fine-Grained Breathing Monitoring in Driving
  Environments Utilizing Acoustic Signals"/Wi-Fi line, IMWUT 2019 (verify modality split
  before external citation).
- [R13] Abdelnasser, Harras, Youssef. "UbiBreathe: A Ubiquitous Non-invasive WiFi-based
  Breathing Estimator", PerCom 2015.
- [R14] Mammen et al. "WiSleep: Inferring Sleep Duration at Scale Using Passive WiFi
  Sensing", IMWUT 2021. https://arxiv.org/pdf/2102.03690
- [R15] "Monitoring the Sleep Respiratory Rate with Low-Cost Microcontroller Devices"
  (two ESP32s), Applied Sciences 2024. https://www.mdpi.com/2076-3417/14/15/6458

Localization:
- [R16] Xiong, Jamieson. "ArrayTrack: A Fine-Grained Indoor Location System", NSDI 2013.
  https://www.usenix.org/conference/nsdi13/technical-sessions/presentation/xiong
- [R17] Kotaru et al. "SpotFi: Decimeter Level Localization Using WiFi", SIGCOMM 2015.
  https://dl.acm.org/doi/10.1145/2785956.2787487
- [R18] Vasisht, Kumar, Katabi. "Decimeter-Level Localization with a Single WiFi Access
  Point" (Chronos), NSDI 2016. https://www.usenix.org/conference/nsdi16/technical-sessions/presentation/vasisht
- [R19] Qian et al. "Widar: Decimeter-Level Passive Tracking via Velocity Monitoring
  with Commodity Wi-Fi", MobiHoc 2017. https://dl.acm.org/doi/10.1145/3084041.3084067
- [R20] Qian et al. "Widar2.0: Passive Human Tracking with a Single Wi-Fi Link", MobiSys
  2018. https://dl.acm.org/doi/10.1145/3210240.3210314
- [R21] Zheng et al. "Zero-Effort Cross-Domain Gesture Recognition with Wi-Fi"
  (Widar3.0), MobiSys 2019; TPAMI 2021. https://cswu.me/papers/mobisys19_widar3_paper.pdf;
  https://tns.thss.tsinghua.edu.cn/widar3.0/
- [R22] Li et al. "IndoTrack: Device-Free Indoor Human Tracking with Commodity Wi-Fi",
  IMWUT 2017. https://dl.acm.org/doi/10.1145/3130940
- [R23] Ai et al. "D-Watch: Embracing 'Bad' Multipaths for Device-Free Localization with
  COTS RFID/WiFi", INFOCOM 2017; IEEE/ACM ToN. https://dl.acm.org/doi/10.1109/TNET.2017.2747583
- [R24] Qian et al. "Fusang", NSDI 2018 — device-free tracking; title/venue UNVERIFIED
  in this desk pass; do not cite externally without checking.
- [R25] Fresnel-zone model line (Wu, Zhang et al., IEEE TMC 2017-2019); review:
  "WiFi CSI-based device-free sensing: from Fresnel zone model to deep learning",
  2021. https://link.springer.com/article/10.1007/s42486-021-00077-z

ESP32 ecosystem:
- [R26] Hernandez, Bulut. ESP32-CSI-Tool, WiNTECH 2019.
  https://github.com/StevenMHernandez/ESP32-CSI-Tool; https://stevenmhernandez.github.io/ESP32-CSI-Tool/
- [R27] Hernandez, Bulut. "WiFi Sensing on the Edge: Signal Processing Techniques and
  Challenges for Real-World Systems", IEEE COMST 2023 (see toolkit site citation list).
- [R28] Khan et al. "Wi-ESP: A Tool for CSI-based Device-Free Wi-Fi Sensing", CIT 2020.
  https://wrlab.github.io/Wi-ESP/
- [R29] Pace. ESPectre (open source). https://github.com/francescopace/espectre;
  https://espectre.dev/
- [R30] "CSI-Bench: A Large-Scale In-the-Wild Dataset for Multi-task WiFi Sensing"
  (edge IoT devices), 2025. https://arxiv.org/html/2505.21866v1
- [R31] "Tools and Methods for Achieving Wi-Fi Sensing in Embedded Devices", Sensors
  2025. https://www.mdpi.com/1424-8220/25/19/6220

Cross-domain:
- [R32] Jiang et al. "Towards Environment Independent Device Free Human Activity
  Recognition" (EI), MobiCom 2018. https://dl.acm.org/doi/10.1145/3241539.3241548
- [R33] "A Survey on Wi-Fi Sensing Generalizability: Taxonomy, Techniques, and
  Datasets", 2025. https://arxiv.org/html/2503.08008v2
- [R34] "DATTA: Domain-Adversarial Test-Time Adaptation for Cross-Domain WiFi Sensing",
  2024. https://arxiv.org/html/2411.13284v1
- [R35] "Mean Teacher-based Cross-Domain Activity Recognition Using WiFi Signals", 2023.
  https://www.researchgate.net/publication/369214327
- [R36] "Adversarial AI applied to cross-user inter-domain and intra-domain WiFi
  sensing", PLOS ONE 2024. https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0298888

Fusion:
- [R37] Dahal, Biswas, Gurbuz, Gurbuz. "Comparison Between Wi-Fi-CSI and Radar-based
  HAR", IEEE RadarConf 2022. https://par.nsf.gov/servlets/purl/10574359
- [R38] "Multi-Modal Fusion Sensing: A Comprehensive Review of Millimeter-Wave Radar
  and Its ...", IEEE COMST 2024. https://dl.acm.org/doi/abs/10.1109/COMST.2024.3398004
- [R39] Multimodal human sensing (Wi-Fi/mmWave/vision), ICLR 2025.
  https://proceedings.iclr.cc/paper_files/paper/2025/file/f25602918e8a0d0c86e3c...
- [R40] "Neuro-Symbolic Fusion of Wi-Fi Sensing Data for Passive Radar", 2024.
  https://arxiv.org/html/2407.04734

Tooling/datasets generation:
- [R41] Halperin et al. "Tool Release: Gathering 802.11n Traces with Channel State
  Information" (Linux 802.11n CSI Tool), SIGCOMM CCR 2011.
- [R42] Xie, Li, Li. "Precise Power Delay Profiling with Commodity WiFi" / Atheros CSI
  Tool, Internetware 2015.
- [R43] Gringoli et al. "Free your CSI: A Channel State Information Extraction Platform
  For Modern Wi-Fi Chipsets" (Nexmon CSI), WiNTECH 2019.
- [R44] Jiang et al. "PicoScenes: Enabling Modern Wi-Fi ISAC Research", WiNTECH 2021.
  https://ps.zpj.io/
- [R45] CSIKit (multi-format Python CSI processing incl. ESP32).
  https://github.com/Gi-z/CSIKit
- [R46] csiread (fast parser for Intel/Atheros/Nexmon/ESP32/PicoScenes).
  https://github.com/citysu/csiread
- [R47] "Generative AI for Data Augmentation in Wireless Networks" (covers diffusion-
  based Wi-Fi sensing data generation), 2024. https://arxiv.org/html/2411.08341v1
- [R48] "Generative AI Meets Wireless Sensing: Towards Wireless Foundation Models",
  2025. https://arxiv.org/html/2509.15258v1

Caveats on references: [R12], [R13], [R24], [R32] DOI, and [R41]-[R43] exact venues are
from standard knowledge of the field, not re-verified by fetching each page in this pass;
all URLs above were returned by live search except those for [R1]-[R3], [R7], [R8],
[R16]-[R18], [R32], which follow the standard ACM/USENIX DOI patterns. Re-verify before
any external publication use.
