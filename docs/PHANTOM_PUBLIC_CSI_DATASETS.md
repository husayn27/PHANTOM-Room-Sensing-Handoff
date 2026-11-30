# PHANTOM Phase 6: public Wi-Fi CSI dataset assessment

Date: 2026-11-30. Status: DESK RESEARCH (web sources only; no PHANTOM recordings touched,
no serial access). Purpose: assess whether publicly available Wi-Fi CSI datasets can
meaningfully supplement PHANTOM's training/evaluation data.

PHANTOM reference configuration (facts from `docs/PHANTOM_WIFI_CAPABILITIES.md` and the
cycle-2 handoff): 2x ESP32, single antenna per node, one TX->RX link, 56 logged HT20
L-LTF subcarriers (raw 128-byte I/Q payload, complex, interleaved I/Q bytes preserved at
20 Hz over the adopted compact-b64 transport), 2.4 GHz, 20 Hz sampling (deployed
features at 5 Hz), class set EMPTY / STATIONARY / WALKING, 4 s causal windows.

Honesty note: every "access/license" line below is what the hosting page states as of
2026-11-30. Where a dataset page states no license, that is stated explicitly; absence
of a license means redistribution/derivative use is NOT granted by default.

## 1. Dataset inventory

### 1.1 WiMANS (ECCV 2024, Imperial College London)

- Access: Kaggle (https://www.kaggle.com/datasets/shuokanghuang/wimans) — requires a
  Kaggle account, i.e. REGISTRATION. Not downloaded.
- License: no explicit dataset license on the Kaggle page or repo; the paper is
  CC BY-NC-SA 4.0. Treat as research-use, non-redistributable.
- Hardware: two PCs with Intel 5300 NICs (Linux 802.11n CSI tool), 3 TX + 3 RX antennas.
- Format: raw complex CSI in .mat (3000 x 3 x 3 x 30) plus precomputed amplitude .npy;
  30 subcarriers per antenna pair; dual band (2.4 GHz ch 12, 5 GHz ch 64); 1000 Hz;
  3 s samples; 11286 samples, 9.4 h; 3 environments (classroom, meeting room, empty
  room); 6 volunteers; labels: per-user identity, location, activity (9 classes incl.
  "Nothing"); 0–5 simultaneous users per sample; synchronized video.
- Conditions covered that PHANTOM lacks: MULTI-PERSON (0–5 users), multiple rooms,
  empty-room ("Nothing" / 0-user) samples.

### 1.2 Widar3.0 (Tsinghua, TPAMI/MobiSys)

- Access: application form via the project site (tns.thss.tsinghua.edu.cn/widar3.0);
  requires requesting access — REGISTRATION/AGREEMENT. Not downloaded. A processed BVP
  version is mirrored in the SenseFi Google Drive (no registration, see 1.5) and a
  Kaggle competition copy exists (registration).
- Hardware: Intel 5300, 3 RX antennas, 30 subcarriers, 5 GHz, ~1000 Hz.
- Format: raw CSI .dat plus derived BVP (body-coordinate velocity profile) tensors
  (22 x 20 x 20 per sample in the SenseFi mirror).
- Content: 22 gestures, 16 users, 5 locations x 5 orientations, 3 environments,
  ~270k instances. Gesture-focused; no empty-room or breathing data.
- Conditions PHANTOM lacks: none of the target ones (gestures are PHANTOM capability 8,
  rated weak; BVP domain-invariant features are interesting methodologically).

### 1.3 SignFi (William & Mary, UbiComp 2018)

- Access: direct Box links on https://yongsen.github.io/SignFi/ — download itself does
  not need an account, BUT the page presents a Terms-of-Use agreement (non-commercial,
  non-transferable, no redistribution) that the user accepts by downloading. Files are
  1.3–1.9 GB each (> 5 GB total). Not downloaded (size + click-through terms).
- Hardware: Intel 5300 (802.11n CSI tool), 3x3 antennas, 30 subcarriers per pair,
  5 GHz; uplink and downlink traces.
- Format: complex CSI (.mat, size 200 x 30 x 3 x N per instance set); 200-sample
  segments; 276 sign words, 5520 + 2760 + 7500 instances; lab + home environments.
- Task (sign-language gestures) is orthogonal to PHANTOM's occupancy/activity goals.

### 1.4 WiAR (Guo et al., IEEE Access 2019)

- Access: public GitHub mirror (github.com/linteresa/WiAR) containing 3 of the 10
  volunteers; no registration. Repo is ~918 MB — too large for the < 200 MB subset
  budget, and the repo states NO license (citation request only). Not downloaded.
- Hardware: ThinkPad T400 + Intel 5300, 3 antennas, 30 subcarriers, 30 Hz, 5 GHz.
- Format: raw Intel CSI tool .dat (complex CSI extractable with read_bfee); 16
  activities, 30 repetitions per volunteer, 3 environments (empty room, meeting room,
  corridor per the paper).
- Rate match note: 30 Hz is the closest sampling rate to PHANTOM's 20 Hz among the
  Intel-5300 datasets.

### 1.5 NTU-Fi (NTU MARS, SenseFi benchmark)

- Access: processed amplitude data via a public Google Drive folder linked from
  github.com/xyanchen/WiFi-CSI-Sensing-Benchmark (no registration); code MIT-licensed.
  Also a Kaggle mirror (registration). Not downloaded (Google Drive multi-file bulk
  download not attempted; documented instead).
- Hardware: Atheros AR9580-class NIC (Atheros CSI tool), 3 antennas, 114 subcarriers,
  5 GHz, 500 Hz.
- Format: SenseFi ships amplitude-only arrays (3 x 114 x 500). Complex CSI is not in the
  processed release.
- Tasks: NTU-Fi HAR (6 activities: box, circle, clean, fall, run, walk; 936/264
  train/test) and NTU-Fi-HumanID (14 gaits; 546/294).

### 1.6 WiHF (INFOCOM 2020)

- This is a METHOD (joint gesture recognition + user identification), not a released
  public dataset. No public download was found. SKIP by non-existence.

### 1.7 ESP32-specific: Strohmayer & Kampel 2023 (TU Wien) — DOWNLOADED

- Access: Zenodo record 8021099, open download, no registration. License: "may be used
  for non-commercial research purposes only", citation requested.
- Hardware: ESP32 nodes (esp-csi firmware family), matching PHANTOM's platform class.
- Format: CSI AMPLITUDE SPECTROGRAMS rendered as PNG images (400 packets at 100 Hz per
  4 s window), plus CSV label files (8:1:1 splits) and meanStd.csv. Raw I/Q is NOT
  included; phase is lost; the subcarrier axis is embedded in a raster image, not
  numerically indexed.
- Content: DP_LOS (392 spectrograms, presence detection, 6 room-presence classes),
  DP_NLOS (384, 5-room NLOS presence), DA_LOS (392, 3 activity classes: none / walking /
  walking+arm-waving), DA_NLOS (384, same, through-wall).
- Local copy: `datasets/public/esp32-strohmayer-kampel-2023/` (4 zips, md5-verified
  against the Zenodo manifest, extracted; ~34 MB total). Gitignored directory; kept
  strictly separate from `recordings/`.
- Conditions covered that PHANTOM lacks: MULTI-ROOM presence and NLOS/through-wall
  presence, on ESP32 hardware.

### 1.8 Breathing/respiration references

- NIST Public Data Repository: "Raw data used to investigate the use of Wi-Fi signals
  to monitor human respiratory motion" (catalog.data.gov / NIST PDR, 2023; companion to
  "Monitoring Respiratory Motion With Wi-Fi CSI"). Open government download, no
  registration. Data are from an anatomically correct breathing manikin (ground truth
  by construction). Hardware is USRP-class SDR, not ESP32; format is raw complex
  captures. This is the ONLY public breathing-reference CSI dataset found.
- eHealth CSI (2023): health-activity CSI dataset; access via authors/ResearchGate —
  REGISTRATION-equivalent. Not pursued.
- No public ESP32 breathing dataset with reference labels was found.

### 1.9 Other candidates noted, not pursued

- CSI-Bench (arXiv 2505.21866, 2025): large in-the-wild multi-task dataset spanning
  multiple COTS platforms (reported to include several NIC families; verify platform
  list before use). Kaggle-hosted — REGISTRATION. Would be the first thing to re-examine
  if a Kaggle account is ever in scope.
- OPERAnet, MM-Fi, FallDeFi, ARIL, UT-HAR (ermongroup), SHARPax: all Intel 5300 /
  Atheros / SDR based, similar compatibility profile to the datasets above; FallDeFi is
  the only fall-detection one (relevant to H3 fast-motion) but shares the
  hardware/format gap.

## 2. Compatibility matrix vs PHANTOM

| Dataset | NIC | Antennas | Subcarriers | Complex? | Rate | Rate vs 20 Hz | Subcarrier mapping | Verdict |
|---|---|---|---|---|---|---|---|---|
| WiMANS | Intel 5300 | 3x3 | 30/pair | yes (.mat) | 1000 Hz | 50x | different set (5300 reports 30 of 56 HT20 groups, own indexing) | USE_WITH_CAVEATS |
| Widar3.0 | Intel 5300 | 1x3 | 30/pair | yes | 1000 Hz | 50x | same 5300 caveat; BVP is antenna-array-derived, unreproducible on 1 antenna | SKIP (for PHANTOM's goals) |
| SignFi | Intel 5300 | 3x3 | 30/pair | yes | ~200 Hz | 10x | same | SKIP (task mismatch) |
| WiAR | Intel 5300 | 1x3 | 30/pair | yes (.dat) | 30 Hz | 1.5x | same | USE_WITH_CAVEATS |
| NTU-Fi (SenseFi) | Atheros 9580 | 1x3 | 114 | NO, amplitude only | 500 Hz | 25x | 802.11n 40 MHz grid, incompatible indexing | USE_WITH_CAVEATS (feature-level only) |
| ESP32 Strohmayer | ESP32 | 1x1 | embedded in PNG | NO, amplitude raster only | 100 Hz | 5x | esp-csi 64/128-bin layout, but only as image axis | USE (closest hardware) |
| NIST breathing | USRP SDR | 1x1 | wideband | yes | high | - | SDR, no mapping | USE_WITH_CAVEATS (H4 reference only) |

Key incompatibilities, stated plainly:

1. Subcarrier mapping. Intel 5300 reports 30 subcarrier groups of the 56 occupied HT20
   tones with its own ordering and 3 antenna pairs; Atheros reports 114 bins (different
   decimation); ESP32 reports 56 LLTF + 56 HT-LTF bins for HT20. There is NO exact
   tone-level correspondence. Any cross-dataset combination must use per-dataset
   window-level features (variance, correlation, spectral moments) rather than raw
   per-subcarrier channels, or a learned per-domain input stem.
2. Rate. Public datasets are 30–1000 Hz; PHANTOM is 20 Hz. Combining requires
   decimating public data to 20 Hz (loses their Doppler advantage) or accepting
   feature-statistic mismatch. Temporal features computed at 1000 Hz do not transfer to
   20 Hz (PHANTOM's own csi20-01 showed even 20 Hz's 2.5–10 Hz band is noise on soak
   data; a 1000 Hz-trained representation is not downward compatible).
3. Amplitude scale. Intel/Atheros amplitudes are AGC- and scale-dependent arbitrary
   units; ESP32 esp-csi amplitudes are in different units again. Standardization per
   dataset (z-score per window per subcarrier, as run-03/adapt-01 already do per room)
   is mandatory; even then, between-block drift (the B01 failure mode) is
   hardware-specific and will not cancel.
4. Phase. PHANTOM phase is single-antenna, per-packet sanitized; Intel/Atheros phases
   carry their own CFO/SFO/PBD artifacts (the SignFi offset-removal code exists
   precisely for this). Phase features are not cross-hardware comparable.
5. Antennas. Every Intel/Atheros dataset above is multi-antenna; PHANTOM is 1x1.
   Antenna-dimension features (BVP, AoA, cross-antenna ratios) are unreproducible.

## 3. Which datasets contain the conditions PHANTOM lacks

- Empty-vs-occupied room sequences: WiMANS (0-user "Nothing" groups, 3 rooms) — best
  public source. ESP32 Strohmayer DP_* ("no presence" class, 1 LOS + 5 NLOS rooms).
- Stationary presence: WiMANS (Nothing/Rotation minimal; no explicit seated-still
  class) — partial. NTU-Fi, WiAR: no.
- Breathing / periodic subtle motion with reference: NIST PDR manikin dataset only
  (SDR hardware). No ESP32 breathing dataset exists publicly.
- Multi-room: ESP32 Strohmayer DP_NLOS (5 rooms, NLOS); WiMANS (3 rooms).
- Multi-person: WiMANS only (0–5 users, per-user labels). Directly relevant to
  capability 6, which PHANTOM rates NOT FEASIBLE on current hardware — WiMANS data
  cannot change that hardware verdict, only inform whether the ceiling is
  hardware-imposed (it is: WiMANS uses 3x3 antennas at 1000 Hz).
- Fast motion (H3): UT-HAR (lie down/fall/run, Intel 5300) and FallDeFi; 1000 Hz only,
  so usable only as method references, not as training data for a 20 Hz system.

## 4. Pretrain-on-public -> adapt-to-ESP32 feasibility

Verdict: WEAK TO NEGATIVE for direct transfer; plausible only at the
feature/representation level with a carefully scoped protocol.

- Raw-level transfer (train on public CSI, fine-tune on PHANTOM CSI): NOT defensible.
  The input spaces differ in subcarrier count/indexing, antenna count, rate, units, and
  artifact structure; there is no aligned input layer to fine-tune from.
- Feature-level transfer: defensible in a narrow form. Use hardware-invariant window
  features (temporal variance, subcarrier-correlation structure, normalized spectral
  moments — the same family PHANTOM's run-03 feature groups use, and note adapt-01
  showed var/phase/amp groups are already room-absolute). Pretrain on public data
  decimated to 20 Hz with these features computed identically; adapt with the labeled
  bedroom trials from the crossroom-01 TRIAL_PLAN; held-out evaluation ONLY on PHANTOM
  windows, cluster-bootstrapped by trial exactly as eval-01 does. Any gain must beat the
  run-03 rule (+0.05, CI excluding 0, positive all folds). Honest expectation: small or
  zero — the binding constraint identified in eval-01 is between-session drift on
  PHANTOM's own hardware, which foreign-hardware pretraining does not address.
- Representation-level transfer (self-supervised encoder on public CSI, probe on
  PHANTOM): plausible as an experiment (SenseFi's AutoFi did exactly this across
  Atheros datasets), but Atheros->Atheros transfer is much easier than Intel->
  ESP32-1x1-20Hz. Worth one bounded experiment at most; not a data-substitute.
- What public data CANNOT do: replace the labeled bedroom trial plan (TRIAL_PLAN.md
  remains the data gate for H1/H2), fix the B01 drift failure mode, or unlock breathing
  (H4) — that needs the PHANTOM breathing protocol from PHANTOM_WIFI_CAPABILITIES.md
  section 9, optionally cross-checked against the NIST manikin dataset for method
  validation.

## 5. Per-dataset verdicts

- ESP32 Strohmayer & Kampel (downloaded): USE — same hardware class, presence/activity
  labels, multi-room NLOS. Caveats: amplitude-only PNG rasters (no raw CSI, no phase,
  no exact subcarrier values), 100 Hz decimated to images, tiny (384–392 samples each),
  non-commercial license. Use for method sanity checks and presence-detection feature
  validation, not for training PHANTOM's experts.
- WiMANS: USE_WITH_CAVEATS — unique empty-room and multi-person labels, but Kaggle
  registration, no explicit license, Intel 5300 3x3 @ 1000 Hz. Fetch only if/when a
  Kaggle account is acceptable; then use decimated-to-20 Hz single-antenna-pair
  amplitude subsets for the multi-person ceiling analysis (capability 6).
- WiAR: USE_WITH_CAVEATS — closest rate (30 Hz), complex CSI, activity classes overlap
  PHANTOM's; but ~918 MB, no license stated, only 3/10 volunteers mirrored.
  Feature-level use only after decimation; verify redistribution rights before keeping
  any copy.
- NTU-Fi: USE_WITH_CAVEATS — amplitude-only (matches PHANTOM's deployed feature family),
  public Drive access; Atheros indexing and 500 Hz mean feature-level only.
- SignFi: SKIP — task mismatch (276 sign gestures), > 5 GB, click-through terms.
- Widar3.0: SKIP for PHANTOM's goals — gesture + BVP (antenna-array-derived);
  capability 8 is rated weak and BVP is unreproducible on 1 antenna.
- WiHF: SKIP — no public dataset exists.
- NIST breathing: USE_WITH_CAVEATS — only breathing-reference data found; SDR hardware;
  use as H4 method reference (breathing band-power protocol validation), not as
  training data.

## 6. Downloads performed

Exactly one: Strohmayer & Kampel 2023 ESP32 datasets from Zenodo record 8021099
(open access, no registration), into `datasets/public/esp32-strohmayer-kampel-2023/`
(DP_LOS, DP_NLOS, DA_LOS, DA_NLOS; zips md5-verified against the Zenodo manifest and
extracted; ~34 MB total, well under the 200 MB cap). All other datasets require
registration, click-through agreement, or exceed the size budget and were documented
instead. No PHANTOM recordings were read; no serial devices were touched.
Provenance: public data lives only under `datasets/public/` (gitignored); PHANTOM
physical recordings live only under `recordings/`; never mix them.
