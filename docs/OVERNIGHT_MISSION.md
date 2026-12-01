# Overnight Mission State (resume anchor)

Mission: autonomous overnight R&D, Wi-Fi CSI focus (see user brief 2026-12-01).
This file is the durable resume anchor; append milestone state here and to
`experiments/overnight-20261201/ledger.jsonl` (JSONL, one event per line).

## Hard constraints (from the brief)

- No hardware interaction, no reflashing, no purchases. Hardware may be off.
- Never fabricate results; never silently discard recordings; never contaminate
  the frozen test partition; never claim unvalidated capabilities.
- Recordings are READ-ONLY for all research code.
- Fit all preprocessing on train only. Grouped CV (trial/session-level groups).
- At most 1-2 heavy CPU jobs at once (8 cores, 16 GiB RAM, MacBook thermals).
- Keep the working system recoverable: git checkpoints after each milestone.

## Anchors

- Git tag: `overnight-20261201-start` (commit 9341ba8 + mission commit).
- Checkpoint: `backups/overnight-checkpoint-20261201/` (hashes + README).
- Firmware/network checkpoint: `backups/pathb-deployed-checkpoint-20261130/`.
- Ledger: `experiments/overnight-20261201/ledger.jsonl`.
- Classroom acquisition: `recordings/classroom/acquisition-20261201T014041Z-classroom`
  (journals: radar1/, radar2/ events.jsonl; monotonic clock domain).
- Trial labels: `experiments/classroom/trials/session-20261201T014051Z/trials.jsonl`
  (65 done / 17 skipped / 2575 s; occupants 0x3, 1x43, 2x19).
- Bedroom wireless journals are WALL-clock domain (pre-9341ba8); classroom is
  MONOTONIC. Key off session.json:clock_domain.
- Deployed engines for the frozen baseline: `experiments/phase8-adaptive-20261128/run-01`
  (wifi/radar/combined pipelines via phantom_app route_decision + phantom_adaptive),
  `experiments/phase7-prelim-20261128/run-02` (dual_radar-cnn baseline).
- Resource guard: experiments/overnight-20261201/resource-guard.jsonl (60 s samples).

## Milestone state (updated as phases complete)

- [x] P0 preservation: checkpoint + hashes + ledger + tag. Stack stopped cleanly.
- [x] P1 dataset audit (tool: phantom_trial_audit.py; report + manifest; test partition FROZEN) — 81cc9e4
- [x] P2 frozen baseline — 9e81098 (experiments/overnight-20261201/baseline/)
- [x] P3 representations — 1d0c62e; winners common_mode (cls3 .878), pca (occ AUROC .9994); report in rep-study/
- [~] P4/P5 heads + architectures — running (reps common_mode,pca,norm_amp; CSI/radar/fused views; counting + cascade)
- [~] P6 open-set (LAO) — running (7 novelty scores, single-person LAO + two-person family)
- [~] P9 counting / two-person — counting head inside P4/P5 run
- [~] P10/P11 cross-env + ablation — ablation inside P4/P5 run; cross-config harness committed, runs next
- [ ] P12-14 live engine + playground + replay
- [ ] P7/P8 novelty archive + continual workflow
- [ ] P15 embedded
- [ ] P16 reliability
- [ ] P17-19 reporting

## Resume procedure (if a new session picks this up)

1. Read this file + tail of the ledger. 2. `git log --oneline` since the tag.
3. Confirm the resource guard is running (relaunch if not).
4. Continue from the first unchecked milestone; keep priorities from the brief.
