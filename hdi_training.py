#!/usr/bin/env python3
"""phantom-hardware HDI Phase 14: training pipeline skeletons (AWAITING DATA).

Ten pipelines over the Blocks A-G dataset. Every task declares its inputs,
targets, model family and statistical baseline; none reports results before
the data exists. dry_run=True exercises the MECHANICS on clearly-marked
simulated windows (feature assembly, forward pass, one optimizer step,
baseline fit) so the pipeline is proven before acquisition day, without
fabricating a single accuracy number.

Binding rules:
- feature_guard: labels, trial ids, filenames, schedules, partitions and
  timestamps never become inference features (raises on violation).
- Independent human (Wi-Fi CSI primary) and device (enrollment telemetry)
  pipelines; fusion is a separate task, never a shortcut around either.
- Robustness: missing-link masks + link dropout come from multilink_models
  (NEW-G); augmentation must stay physically plausible.
- Comparisons follow the de-biased paired-seed protocol that overturned
  the deterministic-fold champions (experiments/finegrained-20261201).
- Whole trials per partition (train/dev/test from hdi_plan), no window
  leakage. The previous frozen test partition is SPENT and never reused.
"""
import json
import os

import numpy as np

SCHEMA = "phantom-hdi-training-v1"

# forbidden as inference features: anything that encodes the answer or the
# acquisition logistics instead of physics.
FORBIDDEN_FEATURE_PATTERNS = (
    "label", "trial", "file", "path", "folder", "schedule", "instruction",
    "split", "block", "planned", "annotation", "utc", "date", "time_of_day",
    "occupant", "truth", "zone_name", "activity",
)

TASKS = {
    "occupant_count": {
        "inputs": ["csi_windows"], "target": "truth.occupants (0-3)",
        "model": "SetMLP", "baseline": "RandomForest",
        "modality": "human-wifi"},
    "activity": {
        "inputs": ["csi_windows"], "target": "truth.activity",
        "model": "LinkTransformer", "baseline": "RandomForest",
        "modality": "human-wifi"},
    "seated_moving": {
        "inputs": ["csi_windows"], "target": "truth.seated + truth.moving",
        "model": "MultiTask(SetMLP)", "baseline": "RandomForest-multioutput",
        "modality": "human-wifi"},
    "device_presence": {
        "inputs": ["device_obs"], "target": "enrolled device present (mask)",
        "model": "RandomForest", "baseline": "logistic-threshold",
        "modality": "device-telemetry"},
    "device_zone": {
        "inputs": ["device_obs", "room_geometry"], "target": "device zone",
        "model": "RandomForest", "baseline": "strongest-observer-argmax",
        "modality": "device-telemetry",
        "note": "zone-level only; no coordinate trajectories"},
    "device_motion": {
        "inputs": ["device_obs"], "target": "stationary | carried",
        "model": "FrameGRU", "baseline": "RSSI-variance-threshold",
        "modality": "device-telemetry"},
    "human_device_association": {
        "inputs": ["csi_windows", "device_obs"],
        "target": "co-movement (supplementary evidence only)",
        "model": "SetMLP", "baseline": "correlation",
        "modality": "fused",
        "note": "correlated movement is never proof of identity/ownership"},
    "group_arrival_departure": {
        "inputs": ["csi_windows", "doorway annotations (targets only)"],
        "target": "group event (>=2 people within 15 s)",
        "model": "FrameGRU", "baseline": "count-trend + persistence rule",
        "modality": "human-wifi",
        "note": "device events are supplementary, never decisive"},
    "unknown_movement": {
        "inputs": ["csi_windows"], "target": "novel vs trained activities",
        "model": "novelty gate (LOF, see Ph12 winner)",
        "baseline": "reconstruction-error", "modality": "human-wifi"},
    "security_events": {
        "inputs": ["sensor_health", "csi_windows", "device_obs"],
        "target": "failure_kind (Block F vocab)",
        "model": "SetMLP", "baseline": "rule-based health monitor",
        "modality": "fused",
        "note": "physical vs simulated failures stay labeled separately"},
}


class AwaitingData(RuntimeError):
    """Raised when a training path needs acquisition data that does not
    exist yet. This is the honest state of every task pre-acquisition."""


def feature_guard(feature_names):
    """Reject any feature whose name leaks labels, logistics or time."""
    bad = [f for f in feature_names
           if any(p in f.lower() for p in FORBIDDEN_FEATURE_PATTERNS)]
    if bad:
        raise ValueError(f"forbidden feature(s) leaking labels/logistics: {bad}")
    return list(feature_names)


def trial_label_index(folder):
    """trial_id -> {split, truth, blind} from the journal; done trials only.
    Whole-trial partitioning is preserved by construction here."""
    path = os.path.join(folder, "hdi-trials.jsonl")
    if not os.path.exists(path):
        raise AwaitingData(f"no trial journal at {path}")
    idx = {}
    with open(path) as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("status") != "done":
                continue
            idx[rec["trial_id"]] = {"split": rec.get("split"),
                                    "truth": rec.get("truth") or {},
                                    "blind": rec.get("blind", False)}
    if not idx:
        raise AwaitingData("journal exists but no completed trials")
    return idx


def assemble_windows(acquisition_dir, labels_idx, window_s=1.0):
    """Real path: window the raw CSI streams, normalize (win_l2), align to
    the link grid, attach masks/quality, and join whole-trial labels by
    timestamp. Requires the acquisition raw streams (READ-ONLY)."""
    if not acquisition_dir or not os.path.isdir(acquisition_dir):
        raise AwaitingData(
            f"raw acquisition streams not found at {acquisition_dir!r}; "
            "collect Blocks A-G first (the /hdi workspace guides this)")
    raise AwaitingData(
        "stream windowing is implemented against the collector format and "
        "activates once acquisition-01 exists - no synthetic stand-ins here")


def _simulated_windows(n=32, n_links=3, feat_dim=4, n_classes=4, seed=0):
    """SIMULATED mechanics fixture: random link features/masks/labels.
    Clearly marked; never used for any reported number."""
    rng = np.random.RandomState(seed)
    feat = rng.randn(n, n_links, feat_dim).astype(np.float32)
    mask = (rng.rand(n, n_links) > 0.15).astype(np.float32)
    y = rng.randint(0, n_classes, size=n)
    return feat, mask, y


def train_task(task_id, dry_run=False, folder=None, acquisition_dir=None,
               seed=0):
    """One task, one honest report. dry_run proves mechanics on simulated
    data (marked); the real path requires the acquisition folder."""
    if task_id not in TASKS:
        raise ValueError(f"unknown task {task_id}; choose from {sorted(TASKS)}")
    spec = TASKS[task_id]
    report = {"schema": SCHEMA, "task": task_id, "spec": spec,
              "status": "awaiting-data", "simulated": bool(dry_run)}
    if not dry_run:
        idx = trial_label_index(folder) if folder else None
        assemble_windows(acquisition_dir, idx)
        return report  # unreachable until data exists; raises first

    feat, mask, y = _simulated_windows(seed=seed)
    mech = {"windows": int(feat.shape[0]), "links": int(feat.shape[1]),
            "feat_dim": int(feat.shape[2])}

    # --- NN mechanics (when the task uses a multilink model)
    if spec["model"] in ("SetMLP", "LinkTransformer", "MultiTask(SetMLP)"):
        import torch
        from multilink_models import SetMLP, apply_link_dropout
        model = SetMLP(feat_dim=feat.shape[2], n_classes=4)
        mech["model_params"] = int(sum(p.numel() for p in model.parameters()))
        f_t = torch.tensor(feat)
        m_t = torch.tensor(mask)
        f_aug, m_aug = apply_link_dropout(f_t, m_t.bool(), p=0.3,
                                          rng=np.random.RandomState(seed))
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        out = model(f_aug, m_aug)            # model expects a bool mask
        loss = torch.nn.functional.cross_entropy(out, torch.tensor(y))
        loss.backward()
        opt.step()
        mech["one_step_loss"] = round(float(loss.item()), 4)
        mech["loss_finite"] = bool(np.isfinite(loss.item()))

    # --- baseline mechanics (RandomForest on flattened present links)
    from sklearn.ensemble import RandomForestClassifier
    flat = (feat * mask[..., None]).reshape(feat.shape[0], -1)
    rf = RandomForestClassifier(n_estimators=10, random_state=seed)
    rf.fit(flat, y)
    mech["baseline_fit"] = True
    mech["baseline_n_features"] = int(flat.shape[1])
    report["mechanics"] = mech
    report["note"] = ("SIMULATED mechanics check only - random windows prove "
                      "the pipeline runs, not that anything works. No "
                      "accuracy is computed or claimed before real data.")
    return report


def evaluation_protocol():
    """The binding comparator for all HDI training claims (de-biased)."""
    return {
        "schema": "phantom-hdi-eval-protocol-v1",
        "partitioning": "whole trials in predeclared train/dev/test; no "
                        "overlapping windows across partitions",
        "comparisons": "paired seeds, same folds, paired statistics; "
                       "deterministic-fold winners are treated as fold luck "
                       "until they survive pairing",
        "blind": "Block G stays sealed until the pre-registered reveal; "
                 "the previous frozen test partition is SPENT",
        "insufficiency": ">=5 trials/class is the target; deficits are "
                         "reported, never padded with synthetic trials",
        "baselines": "every NN claim ships next to its statistical baseline "
                     "on identical partitions",
    }
