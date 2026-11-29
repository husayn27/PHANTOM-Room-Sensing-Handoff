# Phase 7 · Preliminary within-session models (proof of concept)

**Status: PRELIMINARY_WITHIN_SESSION. Not independently validated.**
All numbers below come from one visit (P7-S01), one room, one participant, one fixed sensor placement and a fixed
trial order. Cross-visit, cross-person and cross-placement performance is unknown. The strict multi-visit gate in
`phantom_five_research.py` (at least 5 independent visits with grouped train/validation/calibration/test) is
unchanged and still governs any validation claim.

Two-person detection is deferred to a future extension. Classes are EMPTY, STATIONARY (one person) and WALKING (one person).

## 1. Dataset audit (`recordings/phase7/P7-S01`)

Every trial was re-verified (hash chain, raw byte coverage, decoded packet parity, recomputed quality, review binding).

| Item | Value |
|---|---|
| Usable trials | 13: 9 static (3 per class, one per block) + 4 event |
| Static duration | 270 s (EMPTY 90 s, STATIONARY 90 s, WALKING 90 s) |
| Event trials | ENTRY_EXIT B02, B03 (50 s each); ENVIRONMENT B02, B03 (30 s each, 1 person declared) |
| Excluded | B03-02-STATIONARY-A01: garbled RX serial lines ("Invalid signed CSI bytes", interleaved radar line). Retried as A02 |
| Skipped | TWO_PEOPLE (all blocks); B01 ENTRY_EXIT and ENVIRONMENT |
| Minimum 5 Hz alignment coverage | 0.992 |

| Stream | Samples | Min rate | Max gap | Sequence gaps |
|---|---|---|---|---|
| radar1 (TX board) | 4300 | 10.0 Hz | 0.13 s | 0 |
| radar2 (RX board) | 4299 | 9.99 Hz | 0.20 s | 0 |
| csi1 (RX board) | 2132 | 4.91 Hz | 0.42 s | 6 |
| accelerometer1 | 4278 | 9.95 Hz | 0.14 s | 0 |
| light1 | 4278 | 9.95 Hz | 0.14 s | 0 |

Observations from the raw streams (not used for labels):

- radar1's own presence flag is on 0.00–0.10 of frames in EMPTY trials and 1.00 in every occupied static trial. radar2 shows
  0.00–0.35 presence in EMPTY trials (a residual static reflector, stationary energy about 20).
- The moving-target flag fires in STATIONARY trials too (0.47–0.76 of frames versus 0.61–0.91 in WALKING), so the firmware
  flags alone do not cleanly separate STATIONARY from WALKING.
- Accelerometer standard deviation is the same in all classes (about 0.025 m/s²): it does not register walking at this mounting.
- Both ENVIRONMENT trials show the light ADC switching between about 0 and 80–87. The B02-06 note says "lighting is held
  constant", which the sensor contradicts. The B03-05 ENTRY_EXIT note reads like an environment note. Notes are kept as recorded.

## 2. Method (fixed before looking at results)

- 4 s windows on the causal 5 Hz host-receipt grid (20 steps, 250 ms age tolerance, no filling of missing values), 2 s guards
  at each trial boundary. Training hop 1 s (207 windows); evaluation windows are non-overlapping 4 s (54 windows, 18 per class).
- **Split by complete trials before windowing:** leave-one-block-out, 3 folds (each fold holds out one EMPTY, one STATIONARY
  and one WALKING trial). The code refuses to run if a trial appears in both training and test.
- Normalization (per-channel mean/scale, clip ±10) is fit on the training trials of each fold only.
- Inputs per modality: radar 8 channels each (presence, moving/stationary flags, distances, energies), CSI 56 subcarrier
  amplitudes + RSSI, accelerometer xyz, light ADC.
- Random Forest: per-channel mean, std, range and mean absolute first difference; 300 trees, min leaf 2, balanced classes.
  1D CNN: two 16-filter conv layers, global average pool; up to 400 epochs. With one session there are no separate
  validation trials, so CNN stopping uses the training-loss plateau.
- Windows with any stale stream count as UNKNOWN in every denominator (never dropped).
- Selection rule: highest pooled window macro F1 (2 dp), then lower UNKNOWN rate, then trial macro F1, then lower latency.
  Event trials are never used for training or selection.

## 3. Results: leave-one-block-out, static trials

| Model | Window accuracy | Window macro F1 | UNKNOWN | Occupancy accuracy | Trial macro F1 | Latency end-to-end, median (p95) | Model only |
|---|---|---|---|---|---|---|---|
| CSI only, RF | 0.57 | 0.59 | 9.3% | 0.63 | 0.60 | 15.5 (16.2) ms | 13.0 ms |
| CSI only, CNN | 0.52 | 0.53 | 9.3% | 0.67 | 0.58 | 2.3 (2.8) ms | 0.12 ms |
| Radar 1 only, RF | 1.00 | 1.00 | 0 | 1.00 | 1.00 | 15.5 (16.3) ms | 13.1 ms |
| Radar 1 only, CNN | 0.94 | 0.94 | 0 | 1.00 | 1.00 | 2.3 (2.8) ms | 0.11 ms |
| Radar 2 only, RF | 0.94 | 0.94 | 0 | 0.98 | 0.93 | 15.7 (16.4) ms | 13.1 ms |
| Radar 2 only, CNN | 0.94 | 0.94 | 0 | 0.94 | 1.00 | 2.3 (2.8) ms | 0.11 ms |
| Dual radar, RF | 1.00 | 1.00 | 0 | 1.00 | 1.00 | 15.8 (16.3) ms | 13.1 ms |
| **Dual radar, CNN (selected)** | **1.00** | **1.00** | **0** | **1.00** | **1.00** | **2.3 (2.7) ms** | **0.11 ms** |
| Full fusion (5 streams), RF | 0.87 | 0.91 | 9.3% | 0.91 | 0.93 | 15.6 (16.2) ms | 13.2 ms |
| Full fusion (5 streams), CNN | 0.69 | 0.72 | 9.3% | 0.70 | 0.77 | 2.3 (2.6) ms | 0.12 ms |
| Context only (accel + light), RF, diagnostic | 0.61 | 0.62 | 0 | 0.72 | 0.80 | 15.7 ms | 13.2 ms |
| Context only (accel + light), CNN, diagnostic | 0.52 | 0.52 | 0 | 0.63 | 0.36 | 2.3 ms | 0.11 ms |

Latency is one 4 s window on one CPU thread (Apple M1 Pro); end-to-end includes causal alignment from raw buffers.
The selection was a three-way tie at 1.00 (dual radar RF, dual radar CNN, radar 1 RF) broken by latency, so it is not
evidence that the CNN is better than the RF.

Per-fold macro F1 (held-out block 1 / 2 / 3): CSI RF 0.26 / 0.74 / 0.73; CSI CNN 0.17 / 0.53 / 0.73; radar 2 RF
1.00 / 1.00 / 0.82; full RF 0.81 / 0.97 / 0.94; full CNN 0.20 / 0.97 / 0.88; dual radar (both) 1.00 / 1.00 / 1.00.

Confusion matrices (rows: true EMPTY, STATIONARY, WALKING; columns: predicted EMPTY, STATIONARY, WALKING, UNKNOWN):

| Model | EMPTY row | STATIONARY row | WALKING row |
|---|---|---|---|
| Dual radar, CNN | 18 0 0 0 | 0 18 0 0 | 0 0 18 0 |
| Radar 2 only, RF | 18 0 0 0 | 1 15 2 0 | 0 0 18 0 |
| CSI only, RF | 10 7 0 1 | 8 5 3 2 | 0 0 16 2 |
| Full fusion, RF | 17 0 0 1 | 0 14 2 2 | 0 0 16 2 |
| Full fusion, CNN | 11 0 6 1 | 5 11 0 2 | 0 1 15 2 |
| Context only, RF | 11 6 1 0 | 6 11 1 0 | 2 5 11 0 |

## 4. Held-out event checks (final models trained on all 9 static trials)

| Trial | Reference | Dual radar CNN (selected) | Radar 2 only RF | CSI only RF |
|---|---|---|---|---|
| B02-05 ENTRY_EXIT | VACANT 2–9 s / OCCUPIED 13–29 s / VACANT 36–48 s (planned cues) | 4/4, 13/13, 9/9 | 4/4, 13/13, 0.56 | 4/4, 0.92, 0.78 |
| B03-05 ENTRY_EXIT | same | 4/4, 13/13, 8/9 | 4/4, 13/13, 0.56 | 4/4, 13/13, 9/9 |
| B02-06 ENVIRONMENT | OCCUPIED (1 person declared) | **0/6** (EMPTY at about 0.99 score) | 6/6 | 2/6 |
| B03-06 ENVIRONMENT | OCCUPIED (1 person declared) | 6/6 | 6/6 | 4/6 |

Entry/exit timings are planned cue times, not measured crossings. The selected model's B02-05 timeline (1 s hop) is
`EEEEEEEEEWWSSSSSSSSSSSSSSSSSSSSWWEEEEEEEEEE`, which follows the enter, stand, exit protocol.

**Failure case, B02-06:** radar1 saw an essentially empty room (presence 0.23, moving energy 0) while radar2 saw the person
(presence 1.00). In every training trial both radars agree, so the fused models learned to rely on radar1 and output EMPTY.
Radar 2 alone was correct.

### Radar disagreement flag (display safeguard)

Fixed rule, not tuned: flag when the radar-1-only and radar-2-only RF models disagree on VACANT/OCCUPIED. It does not change
the predicted label.

| Data | Flagged |
|---|---|
| Static trials (leave-one-block-out) | 1 of 54 windows (1.9%) |
| B02-06 ENVIRONMENT (the failure above) | 23 of 23 windows (100%) |
| B02-05 / B03-05 ENTRY_EXIT | 21% / 14%, only in windows spanning the entry and exit cues |
| B03-06 ENVIRONMENT | 0% |

## 5. Interpretation

- **Radar carries this result.** LD2410C presence and energy outputs are close to a direct readout of the labels in this
  room. Occupancy mostly reflects the radar's own detector; the learned part is mainly the STATIONARY/WALKING split.
- **Perfect scores are at the ceiling of a tiny test.** 3 trials per class and 18 evaluation windows per class; windows within
  a trial are dependent. The trial bootstrap interval [1.00, 1.00] reflects this, not certainty.
- **CSI is weak and depends on the block** (held-out block 1 macro F1 0.17–0.26). It also loses 9% of windows: one dropped
  5 Hz packet makes a 400 ms gap, beyond the 250 ms tolerance.
- **Full fusion is worse than dual radar.** With 6 training trials per fold, adding 57 CSI channels plus light and
  accelerometer lets the models fit block-specific patterns, and fusion inherits CSI's missing windows.
- **Context sensors are above chance (0.62 macro F1) without measuring people directly.** Plausible causes are body shadow on
  the light sensor and drift that follows the fixed EMPTY → STATIONARY → WALKING order. Treat this as a confound warning.
- **Scores are uncalibrated.** The CNN gave about 0.99 on the wrong B02-06 windows; the RF gave 0.62–0.75. The dashboard labels
  confidence as an uncalibrated score.

## 6. Live dashboard

```bash
python3 phantom_guided_five.py recordings/phase7/P7-S01 \
  --source experiments/phase7-recovery-20261128/acquisition-01 --session P7-S01 --http-port 8773 \
  --resume --model experiments/phase7-prelim-20261128/run-02
```

http://127.0.0.1:8773 now opens with a "Live occupancy (preliminary model)" panel: occupancy (VACANT/OCCUPIED/UNKNOWN), predicted
activity, uncalibrated confidence with a low-score flag below 0.6, class scores, the radar disagreement warning, single-sensor
evidence (radar 1, radar 2, both radars, CSI), readable latest readings from all five sensors, the caveat, and the model's
within-session score. Independent validation is still shown as BLOCKED.

- Inference runs once per second in a background thread, outside the recording lock. Model errors are shown in the panel and
  never stop acquisition or recording. Predictions older than 3 s show as UNKNOWN.
- Live and offline scoring match exactly (maximum probability difference 0 over 326 real windows).
- Full live prediction (selected model + 4 evidence forests + alignment): 53 ms median, 59 ms p95 on recorded windows;
  55–67 ms observed in the running studio. Studio process: about 7% CPU, 131 MB.
- Checkpoints are hash-checked at load; a changed or incomplete deployment is refused.
- No per-sensor attribution of the fused decision is claimed (`sensor_contributions` is null).

## 7. Specific data deficiencies found by this analysis

These are the targeted gaps, in priority order, rather than a general request for more data:

1. **No examples where only one radar sees the person.** This caused the B02-06 miss. Needed: STATIONARY and WALKING trials
   at a spot covered mainly by radar 1 and one covered mainly by radar 2.
2. **Single visit.** Cross-visit performance is unknown; the strict gate needs at least 5 independent visits.
3. **Fixed trial order.** Randomizing the class order within each block would separate class effects from time drift.
4. **No empty-room lighting changes.** Both disturbance trials had one person present, so light-driven false occupancy
   cannot be measured. Needed: ENVIRONMENT trials with 0 people.
5. **One participant; no two-person data** (deferred by decision).

## 8. Files

- `phantom_five_prelim.py`: audit, windowing, leave-one-block-out evaluation, final training, events, disagreement summary, `LivePredictor`.
- `phantom_guided_five.py`: `--model`, `predict_once`, `decision`; behavior without `--model` is unchanged.
- `phantom_guided_five.html`: live model panel at the top of the page.
- Tests: `test_phantom_five_prelim.py` (new, synthetic only), `test_phantom_five.py` (+1), `test_phantom_guided_five.cjs` (+15 assertions).
- `experiments/phase7-prelim-20261128/run-02/`: `results.json` (full metrics, per-window predictions, event timelines),
  `deployment.json`, `models/` (deployed). `run-01/` is the first run; its metrics are identical and it lacks the newer fields.
- Screenshots: `experiments/phase7-prelim-20261128/dashboard-*.png`.

## 9. Validation performed

- Full Python suite: 199 tests OK. Node DOM suites: 6 suites, 165 assertions, all passing.
- Browser: live panel rendered with real data; axe WCAG 2 A/AA audit 0 violations.
- run-02 reproduces run-01 metrics exactly (deterministic seeds).
- Firmware unchanged; no second serial reader opened; the collector ran throughout.
