#!/usr/bin/env python3
"""phantom-hardware HDI Phase 13: data architecture schemas + validators.

One importable description of the acquisition record so the collector,
the HDI conductor, the training pipelines and the dataset docs all agree.
Validators raise ValueError on violations; nothing here mutates raw data
(raw records are immutable by convention - corrections live in separate
annotation/label records, never in-place).

Binding rules:
- planned instructions != confirmed truth != predictions. A record that
  carries a `prediction` key in a truth slot is rejected outright.
- Labels, filenames, trial ids and schedule metadata never become
  inference features (asserted by hdi_training.feature_guard).
- Whole trials stay in one partition (train/dev/test); no window leakage.
"""

SCHEMA = "phantom-hdi-data-architecture-v1"

LAYOUT = {
    "schema": SCHEMA,
    "root": "recordings/hdi/",
    "entries": {
        "hdi-session.json": "room/participants/sensors/topology snapshot (v1)",
        "room.json": "phantom-hdi-room-v1 geometry + zones + sensor poses",
        "devices.json": "phantom-hdi-device-registry-v1 enrollment state",
        "device-obs.jsonl": "phantom-hdi-device-obs-v1 per-observer RSSI",
        "hdi-trials.jsonl": "phantom-hdi-trials-v1 planned/truth/annotations",
        "hdi-manifest.json": "rebuilt summary; splits predeclared at acquisition",
        "acquisition-XX/": "collector raw streams (READ-ONLY): csi, radar, env",
    },
    "raw_streams": {
        "csi_frame": ["t_ns", "tx_id", "rx_id", "seq", "n_subcarriers",
                      "amplitude[]", "phase[]", "rssi_dbm"],
        "radar_frame": ["t_ns", "radar_id", "presence", "targets[]"],
        "sensor_health": ["t_ns", "sensor_id", "status", "rate_hz",
                          "loss_frac", "sync_residual_ms"],
        "device_obs": ["t_ns", "observer_id", "enrolled_id", "rssi"],
    },
    "label_fields": {
        "occupants": ["total", "seated", "standing", "moving"],
        "activity": ["label per participant or group, from plan vocab"],
        "device": ["presence", "zone", "motion (stationary|carried)"],
        "events": ["doorway_enter/exit timestamps", "count_pre/post",
                   "failure onset/detected/recovered", "disturbances",
                   "unexpected_action corrections"],
    },
    "immutability": ("raw stream files and trials.jsonl are append-only; "
                     "corrections are new records, never edits"),
    "partitions": ["train", "dev", "test"],
}

TRUTH_FORBIDDEN_KEYS = ("prediction", "predicted", "model_output",
                        "inference", "score")


def validate_csi_frame(rec):
    for k in ("t_ns", "tx_id", "rx_id", "seq", "amplitude", "phase"):
        if k not in rec:
            raise ValueError(f"csi_frame missing {k}")
    if len(rec["amplitude"]) != len(rec["phase"]):
        raise ValueError("amplitude/phase length mismatch (complex CSI)")
    if len(rec["amplitude"]) == 0:
        raise ValueError("empty CSI frame")
    if not (-110 <= rec.get("rssi_dbm", -50) <= 0):
        raise ValueError("rssi_dbm out of plausible range")
    return rec


def validate_radar_frame(rec):
    for k in ("t_ns", "radar_id"):
        if k not in rec:
            raise ValueError(f"radar_frame missing {k}")
    return rec


def validate_sensor_health(rec):
    for k in ("t_ns", "sensor_id", "status"):
        if k not in rec:
            raise ValueError(f"sensor_health missing {k}")
    if rec.get("rate_hz") is not None and rec["rate_hz"] < 0:
        raise ValueError("negative rate")
    if rec.get("loss_frac") is not None and not (0 <= rec["loss_frac"] <= 1):
        raise ValueError("loss_frac out of range")
    return rec


def validate_trial_record(rec):
    """HDI journal trial record: planned/truth/annotation separation and the
    prediction ban are enforced structurally here."""
    for k in ("trial_id", "status", "planned"):
        if k not in rec:
            raise ValueError(f"trial record missing {k}")
    if rec["status"] == "done":
        for k in ("start_ns", "end_ns", "duration_actual_s"):
            if k not in rec:
                raise ValueError(f"done trial missing {k}")
        if rec["end_ns"] <= rec["start_ns"]:
            raise ValueError("end before start")
    truth = rec.get("truth") or {}
    for key in truth:
        if any(bad in key.lower() for bad in TRUTH_FORBIDDEN_KEYS):
            raise ValueError(
                f"truth field {key!r} looks like a prediction - predictions "
                "are never ground truth and never journaled as truth")
    for ann in rec.get("annotations") or []:
        if "t_offset_s" not in ann or "kind" not in ann:
            raise ValueError("annotation needs t_offset_s + kind")
        if ann["t_offset_s"] < 0:
            raise ValueError("negative annotation offset")
    if rec.get("blind") and not rec.get("sealed", True):
        if "revealed_utc" not in rec:
            raise ValueError("unsealed blind trial missing revealed_utc")
    return rec


def validate_dataset(folder):
    """Structural audit of an acquisition folder: returns a report dict of
    what exists and whether the readable pieces validate. Never throws on
    missing pieces - acquisition is incremental and honest about gaps."""
    import json
    import os
    report = {"schema": SCHEMA, "folder": folder, "checks": []}

    def check(name, ok, detail=""):
        report["checks"].append({"name": name, "ok": bool(ok),
                                 "detail": detail})

    for fname, label in (("hdi-session.json", "session"),
                         ("room.json", "room"), ("devices.json", "registry"),
                         ("hdi-manifest.json", "manifest")):
        check(label, os.path.exists(os.path.join(folder, fname)),
              fname if os.path.exists(os.path.join(folder, fname)) else "missing")
    trials_path = os.path.join(folder, "hdi-trials.jsonl")
    if os.path.exists(trials_path):
        n_ok = n_bad = 0
        with open(trials_path) as fh:
            for line in fh:
                try:
                    validate_trial_record(json.loads(line))
                    n_ok += 1
                except (ValueError, json.JSONDecodeError):
                    n_bad += 1
        check("trials_valid", n_bad == 0, f"{n_ok} ok, {n_bad} invalid")
    report["complete"] = all(c["ok"] for c in report["checks"])
    return report
