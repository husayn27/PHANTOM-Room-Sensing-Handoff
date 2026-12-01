#!/usr/bin/env python3
"""Ph4 extraction: multi-scale window features from streams.npz.

Scales: 0.5 / 1 / 2 / 4 / 6 / 8 s (hop 50%). Short trials are never
excluded for being short: they contribute the scales that fit, and the
per-scale class-window report makes the coverage explicit.

Background context (empty-room amplitude mean + variance profile) is fit
on the empty-room TRAIN trials only (T001/T002/T002r1). Within-CV folds
share this fit - mildly optimistic, identical for every variant, same
convention as the shipped PCA context.

Output: features-<scale>s.npz {X, names, y_activity, y_cls3, y_occ,
y_count, y_movement, y_two, y_multi, y_transient, group, win_start}
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "viz"))
import signatures as S  # noqa: E402
from feature_lib import FAMILIES, compute_window  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCALES = (0.5, 1.0, 2.0, 4.0, 6.0, 8.0)
ALL_FAMILIES = tuple(FAMILIES.keys())


def fit_ctx(scale=None):
    """Background stats from empty-room TRAIN trials; PCA context from ALL
    train windows at `scale` (mirrors build_windows: fit once on full train,
    shared across CV folds - mild optimism, documented)."""
    _, labels = S.load()
    amps, profs = [], []
    for tid, lab in sorted(labels.items()):
        if lab["split"] == "train" and lab["occ"] == "EMPTY":
            a = S.trial_arrays(tid)
            amps.append(np.where(a["mask"][:, None], a["amp"], np.nan))
            profs.append(S.subcarrier_var_profile(a["amp"], a["mask"]))
    ctx = {}
    if amps:
        A = np.concatenate([a for a in amps], axis=0)
        ctx = {"bg_amp": np.nanmean(A, axis=0), "bg_prof": np.mean(profs, axis=0)}
    if scale is not None:
        A = []
        for tid, lab in sorted(labels.items()):
            if lab["split"] != "train":
                continue
            for _s, amp, _pu, _pa, _m in windows_for(tid, scale):
                A.append(amp.astype(np.float64))
        if A:
            A = np.concatenate(A, axis=0)
            mu = A.mean(axis=0)
            _u, _sv, vt = np.linalg.svd((A - mu)[::max(1, len(A) // 6000)],
                                        full_matrices=False)
            ctx["pca_mu"] = mu
            ctx["pca_v"] = vt[:8]
    return ctx


def windows_for(tid, scale):
    n = int(scale * S.FS)
    hop = max(1, n // 2)
    a = S.trial_arrays(tid)
    amp, pu, padj, mask = a["amp"], a["phase_uw"], a["phase_adj"], a["mask"]
    if len(amp) < n:
        return
    for s in range(0, len(amp) - n + 1, hop):
        m = mask[s:s + n]
        if m.mean() < 0.9:
            continue
        yield s / S.FS, amp[s:s + n], pu[s:s + n], padj[s:s + n], m


def extract(scale, families=ALL_FAMILIES):
    ctx = fit_ctx(scale)
    _, labels = S.load()
    X, names = [], None
    y_act, y_cls3, y_occ, y_cnt, y_mv, y_two, y_multi, y_tr, grp, ws = ([] for _ in range(10))
    per_class = {}
    for tid, lab in sorted(labels.items()):
        if lab["split"] != "train":
            continue
        cls = lab["activity"] or lab["two_person_activity"] or lab["occ"]
        for start, amp, pu, padj, m in windows_for(tid, scale):
            v, n = compute_window(amp, pu, padj, m, ctx, list(families))
            if not np.all(np.isfinite(v)):
                v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
            names = n
            X.append(v)
            y_act.append(lab["activity"] or "")
            y_cls3.append(lab["cls3"] or "")
            y_occ.append(lab["occ"])
            y_cnt.append(lab["occupant_count"])
            y_mv.append(lab["movement"] or "")
            y_two.append(lab["two_person_activity"] or "")
            y_multi.append(",".join(lab["multi_label"]))
            y_tr.append(bool(lab["transient"]))
            grp.append(tid)
            ws.append(start)
            per_class[cls] = per_class.get(cls, 0) + 1
    out = os.path.join(HERE, f"features-{scale}s.npz")
    np.savez_compressed(
        out,
        X=np.asarray(X, dtype=np.float32), names=np.asarray(names),
        y_activity=np.asarray(y_act), y_cls3=np.asarray(y_cls3),
        y_occ=np.asarray(y_occ), y_count=np.asarray(y_cnt),
        y_movement=np.asarray(y_mv), y_two=np.asarray(y_two),
        y_multi=np.asarray(y_multi), y_transient=np.asarray(y_tr),
        group=np.asarray(grp), win_start=np.asarray(ws, dtype=np.float32))
    return out, len(X), len(names or []), per_class


def main():
    report = {}
    for scale in SCALES:
        out, n, d, per_class = extract(scale)
        report[f"{scale}s"] = {"windows": n, "dim": d, "file": os.path.basename(out),
                               "per_class_windows": dict(sorted(per_class.items()))}
        print(f"scale {scale}s: {n} windows x {d} dims -> {os.path.basename(out)}")
    with open(os.path.join(HERE, "extract-report.json"), "w") as fh:
        json.dump({"schema": "phantom-extract-report-v1", "scales": SCALES,
                   "families": list(ALL_FAMILIES), "report": report}, fh, indent=1)


if __name__ == "__main__":
    main()
