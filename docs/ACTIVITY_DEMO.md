# Activity Intelligence — Demonstration Workflow

Audience: operator/demo. Every scenario is marked **[REPLAY]** (recorded stream through the replay path), **[SIM-LIVE]** (recorded stream through the LIVE intake path), or **[PHYSICAL-PENDING]** (needs the TX/RX boards; not yet performed — no replay evidence is substituted for it).

## Quick start

```bash
cd /Users/shivam/esp/phantom-hardware
python3 phantom_app.py --http-port 8777 --mode REPLAY
# open http://127.0.0.1:8777  -> tab "10. Activity Intelligence"
```

The engine loads `models/activity-v1` (sha256-pinned checkpoint). If the bundle is missing, the tab shows ENGINE UNAVAILABLE and the rest of the studio is unaffected. Regenerate: `python3 phantom_activity_train.py --dataset experiments/overnight-20261201/dataset/dataset.npz --meta experiments/overnight-20261201/dataset/dataset-meta.json --out models/activity-v1` (~25 s).

## The 10 scenarios

### 1. Replay walkthrough — statuses on out-of-room data [REPLAY]
Pick any bedroom trial (e.g. B01-03-WALKING-A01), press Play, open tab 10.
Expect: status pill ENV_SHIFT or POSSIBLE_NOVEL (bedroom ≠ classroom training room — this is the honest answer, not a bug), occupancy/cls3 predictions flowing, novelty gauge far right of the red threshold marker, health card shows ~5 Hz CSI (legacy rows counting, CRC failures 0).

### 2. Simulated live — the LIVE intake path [SIM-LIVE]
Press "Stream as Live". The recorded trial streams through accept → ring buffers → LIVE decide with live-mapped timestamps. Expect: mode badge SIMULATED LIVE, the activity tab header shows "SIMULATED LIVE source", tick counter advancing, inference ~70-115 ms.

### 3. Dropout drill — degradation and recovery [SIM-LIVE]
Sim-live includes a scripted disconnect (radar2 drops mid-trial, recurring each loop). Expect: status degrades to UNAVAILABLE while CSI is down, then recovers automatically within a few seconds of reconnect. No stale predictions are shown during the outage.

### 4. Per-view disagreement [REPLAY]
On any running stream, read the per-view table: fused vs CSI-only vs radar-only per head. Bedroom replay shows real disagreement (e.g. count: fused 2 / csi 0 / radar 1). Badges tell you which head is VALIDATED (≥.85), PROVISIONAL (.70-.85) or EXPERIMENTAL (<.70) — radar count and radar movement are EXPERIMENTAL by measurement.

### 5. Novelty gate behavior [REPLAY]
Watch the LOF gauge on bedroom data: score ≈ 10+ vs threshold 1.40 → the engine refuses to pretend bedroom activity is a known classroom class (anti-adoption evidence for softmax-style confidence: it would have said "WALKING, 99%"). Closest-known class is shown for triage.

### 6. Free Movement recording [SIM-LIVE]
Click "Enable Free Movement" while a novel stream runs. Expect: after ~3 sustained novel ticks the header shows "recording evt-…"; the event accumulates 4 s windows with 10 s pre-context. Disable to finalize (or it auto-finalizes after 10 quiet seconds / 300 windows).

### 7. Label and group an event [REPLAY]
In "Unknown events", type a label (e.g. `bedroom-walking-demo`) and a group into the event row. The event flips to LABELED. Labels are user-assigned; predictions are never used as ground truth. Events survive restarts (json + npz on disk).

### 8. Candidate training with non-regression gate [REPLAY]
With ≥1 labeled event (≥8 windows in its class), click "Train candidate from labeled events". Expect ~30-60 s (train features rebuild, then grouped CV). The candidate card shows: new classes, candidate CV, original-class CV vs the archived 0.8771 gate (−0.02 tolerance, fail-closed), then Approve/Reject. Approved candidates are registry entries only — the live engine keeps running activity-v1 until a physically validated bundle replaces it.

### 9. Capability boundary tour [REPLAY]
Read the Provenance card, then `docs/ACTIVITY_CONFUSION.md`: cls3 is the validated head (.882 CV, .996 frozen test); 11-class fine activity is .424 — exposed only as novelty + closest-known, never as a label. The macro 4-class grouping (.666) is the best honest granularity; the record-next list (jumping jacks, arm circles, lunges) is what would extend coverage.

### 10. Physical live validation [PHYSICAL-PENDING]
Not yet performed (boards offline). Checklist when hardware returns:
1. Power TX+RX, confirm PHANTOM-LOCAL AP, collector on 8772 receiving CSI_B64 (CRC-verified) at ~20 Hz and both radars.
2. Launch studio with `--source <acquisition-dir>` (LIVE tail), open tab 10.
3. Empty room 60 s → expect KNOWN + EMPTY (calibrated empty-room threshold).
4. One person standing/walking in the trained spots → expect KNOWN + correct cls3; count 1.
5. Two people → count 2 (VALIDATED 95.5 CV head).
6. An untrained activity → POSSIBLE_NOVEL, then record it via Free Movement.
7. Only after these pass does any live metric get reported; replay/sim-live numbers stay labeled as such.

## Evidence index (all replay/sim-live, none physical)
- Frozen bundle evaluation: `experiments/overnight-20261201/bundle-eval/replay-bundle-metrics.json`
- Sim-live validation: `experiments/overnight-20261201/simlive-validation/simlive-validation.json` (10/10)
- Free Movement: `experiments/overnight-20261201/simlive-validation/free-movement-validation.json` (8/8)
- Learning workflow: `experiments/overnight-20261201/simlive-validation/learning-validation.json` (10/10)
- Full suite: 651 tests + 8 subtests green
