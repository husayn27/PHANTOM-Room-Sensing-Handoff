# Phase 9 temporal reasoning study (temporal-01)

Status: EXPLORATORY_WITHIN_SESSION. One visit, one room, one participant, legacy 5 Hz Phase 7 session.
**Entry/exit cues are PLANNED TIMES (enter 10 s, exit 30 s), not measured crossings**; all "latencies" are
decision time minus planned cue. CSI transition evidence is **n=2 ENTRY_EXIT trials** (B02-05, B03-05); the
radar-side transition evidence from ablation-01 is the same n=2 trials. Deployed-tracker replay is not an
independent test: its state machine and timeouts were designed on these same event trials
(phantom_temporal.py docstring). Tuning used training-fold replays only (for a held fold, the other block's
ENTRY_EXIT trial, i.e. n=1 training transition sequence for folds B02/B03); the held-out folds were scored
exactly once. Read-only: no serial access, nothing deployed or modified.

## A. End-to-end latency budget (measured unless noted)

| component | value | evidence |
|---|---|---|
| acquisition (arrival quantum) | median 0.201 s, p95 0.216 s inter-arrival; window-end staleness median 0.109 s, p95 0.193 s | measured from collector `host_ns` on the 11 replayed labeled trials (5 Hz session); the live 20 Hz collector's quantum is 50 ms (csi20-01). Radio/USB transport upstream of `host_ns` is not observable from recordings |
| feature window | 4.0 s causal + 0.4 s hop | **dominant term.** After the planned 30 s exit cue the causal window contains person data until ~34 s. improve-01 attribution (planned cues): retrained causal 2/4/8 s windows gave B02-05 exit 14.4/12.8/16.8 s and B03-05 14.0 s/not detected/not detected — window length changes exit latency by ±2-4 s while inference is 9 ms |
| model inference | 8.96 ms median (improve-01, deployed RF predict_proba + fuse); 29.9 ms median for the full per-hop evidence+decide path measured here | measured; negligible vs window |
| decision cadence | 0.4 s hop (2.5 Hz, phantom_live9 `interval_s=.4`) | constant; adds up to one hop of quantization |
| tracker dwell | constants: confirm_entry 2 s, release 1 s + vacate 1 s, settle 2 s, exit_max 15 s; **measured dwell = 0.0 s on both labeled exits** (tracker confirmed EXIT at cue+13.6 s on both trials, identical to the sustained Phase 8 decision path, via "Phase 8 decision VACANT and no radar holds a person") | phantom_temporal.py constants + replay. On these two trials the radar-release fast path (release_s+vacate_s = 2 s design headroom) never fired before the decision path, so the deployed tracker added no dwell — and no speedup — vs the raw decision stream |
| automation transition | light_off 120 s, hvac_setback 600 s, arm 1800 s after VACANT (live profile; doubled at LOW reliability) | phantom_automation.py; deliberate downstream delays after detection, not part of detection latency |

**Dominant components:** the 4 s causal feature window (~4 s irreducible person-data retention) plus the
slow CSI/fused posterior decay after it (the remaining ~9-10 s of the observed 13.6 s). Inference (9-30 ms),
cadence (0.4 s) and acquisition (0.2 s) are negligible. The deployed tracker's dwell contributed 0 s on the
labeled transitions. Automation delays are downstream by design.

## B. Methods x (latency, false transitions, empty-room occupancy) — held-out, single pass

Latencies vs planned cues (entry 10 s, exit 30 s), sustained 2 s, n=2 ENTRY_EXIT trials. False transitions are
rising/falling edges on the 9 held-out static replays (3 EMPTY, 6 STATIONARY/WALKING). "EMPTY occupied
fraction" is the per-hop occupied fraction on the 3 EMPTY trials (the coexistence metric; the B01-01 block is
the improve-01 drift failure).

| method | entry latency (B02-05, B03-05) | exit latency (B02-05, B03-05) | exits detected | false entries (EMPTY) | false exits (STATIONARY/WALKING) | EMPTY occupied fraction |
|---|---|---|---|---|---|---|
| phase8_sustained (deployed decisions) | 0.0 s, 2.0 s | 13.6 s, 13.6 s | 2/2 | 0 | 0 | 0.005 |
| deployed_tracker (baseline) | -0.4 s, 2.4 s | 13.6 s, 13.6 s | 2/2 | 0 | 0 | 0.000 |
| dual_timescale (2 s short + 4 s long CSI) | 0.0 s, 2.0 s | 11.2 s, 14.0 s | 2/2 | 0 | **7** | **0.333** |
| spr (P(occ) accumulator) | 0.4 s, 2.4 s | 14.4 s, not detected | 1/2 | **1** | 1 | **0.308** |
| hmm (3-state Viterbi, CSI emissions) | 0.0 s, 2.0 s | 12.8 s, not detected | 1/2 | **2** | **5** | **0.348** |
| cusum (motion-index fast path) | 0.8 s, 3.6 s | not detected, not detected | 0/2 | 0 | 0 | 0.000 |

The tracker also reports exit-onset *estimates* at cue+3.6/4.0 s (its `exit_time` back-estimate from radar
release/motion), but those are estimates against planned cues, not measured crossings, and the confirmed
declaration still takes 13.6 s.

Tuning (training folds only; pre-declared candidates, undetected transition penalized 30 s, false exit on an
occupied static penalized 5 s; zero false entries on training EMPTY trials required where feasible):

- dual_timescale: chose candidate 3 (enter_hi .7 / exit_lo .3 / hops 1 / long_exit .9), the only candidate with
  0 training false entries (others: 4 each). Training EMPTY occupied fraction 0.333.
- spr: chose candidate 0 (up=2, down=2); all 4 candidates had 2 training false entries, penalties 26.1-26.5 s.
- hmm: chose candidate 2 (stay .98); all candidates had 4 training false entries.
- cusum: chose candidate 1 (k = q75 of training-EMPTY motion, h .1); q75/q90 had 0 training false entries,
  q50 had 2.

## C. Coexistence answer

**No: on this evidence, fast CSI entry/exit does not coexist with stable empty-room rejection.** Every fast
path driven by CSI window probabilities inherits the improve-01 B01 empty-block drift: dual_timescale, spr and
hmm all sit at 0.31-0.35 EMPTY occupied fraction (vs 0.005 for the deployed fused decisions and 0.000 for the
deployed tracker), and dual_timescale/hmm add 5-7 false exits on occupied statics (their short-window exit
trigger fires during normal stationary/walking fluctuation). The one method that preserves perfect empty-room
rejection (cusum on the motion index, 0.000 fraction, 0 false transitions) detects **neither** held-out exit at
its tuned sensitivity — on the drifted/quiet post-exit segments the motion index does not fall far enough below
the empty-room reference to reach the CUSUM threshold. Fast and stable did not coexist in any of the four
candidate families: the ones that are fast are false-prone; the one that is stable is blind.

## D. Verdict

**No experimental method beats the deployed tracker on latency without increasing false transitions;
KEEP_DEPLOYED_TRACKER.** Under the improve-01 adoption-rule spirit (CI-aware, fold-consistent):

- dual_timescale is the only method with a faster held-out exit on one trial (11.2 s vs 13.6 s on B02-05) but is
  slower on the other (14.0 s vs 13.6 s) — not fold-consistent — and pays 7 false exits on occupied statics
  plus a 0.333 EMPTY occupied fraction (the exact empty-room failure improve-01 diagnosed). Fails.
- spr and hmm are slower or non-detecting on exits and add false transitions (empty fraction 0.31-0.35). Fail.
- cusum preserves stability but detects 0/2 exits — no latency benefit exists to weigh. Fails.
- With n=2 planned-cue ENTRY_EXIT trials (and n=1 training transition sequence per fold) no CI can exclude 0
  for any latency difference; this is the structural blocker, independent of the negative results above.

**Blocker and required protocol:** measured-crossing entry/exit labels do not exist. What is needed:
experiments/wifi-research/20261130-crossroom-01/TRIAL_PLAN.md (bedroom labeling) **plus** a repeated
measured-crossing entry/exit protocol: door/contact sensor or operator-marked crossing timestamps, >= 5
ENTRY_EXIT trials per block across >= 2 sessions, at the native 20 Hz rate (where H3's sub-second windows
become scoreable), with the drifted-EMPTY-block condition (B01-01 analog) deliberately included so the
coexistence question is scored, not assumed.

## Limitations

- Planned cues, not measured crossings; n=2 ENTRY_EXIT trials (CSI); radar transition evidence is the same n=2
  trials (ablation-01). The tracker was designed on these event trials, so its replay is not independent.
- HMM emissions are fit on the deployed expert's in-sample training probabilities (optimistic).
- The 2 s short-window RF is trained on training-fold windows only; held-out folds were scored once.
- Training-fold tuning had n=1 ENTRY_EXIT sequence for folds B02/B03 (there is no B01 ENTRY_EXIT trial), so
  candidate ranking is itself fragile; this is reported, not hidden.
- B03-02-STATIONARY-A01 is not in the accepted catalog; the static replay set is the 9 accepted static trials.
- All labeled data is the legacy 5 Hz session; at the live 20 Hz rate only the acquisition row of the budget
  changes (0.2 s -> 0.05 s quantum); window, tracker and automation terms are rate-independent.

## Artifacts

- `results.json` — full per-hop replays' metrics, tuning scores, budget numbers.
- `figures/transition-timelines.png` — CSI 4 s / 2 s P(occupied) and deployed tracker state vs planned cues.
- `figures/latency-falsetransition-tradeoff.png` — held-out latency vs false transitions per method.
- `figures/latency-budget.png` — per-component latency budget (log scale).
- Code: `phantom_temporal_study.py`; tests: `test_phantom_temporal_study.py` (15 passed).
