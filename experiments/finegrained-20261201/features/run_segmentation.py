#!/usr/bin/env python3
"""Ph5: run segmenters, score structure on transition trials, and compare
event-based classification vs fixed windows (grouped-by-trial CV, train only).

Outputs: segmentation-report.json, SEGMENTATION.md, seg-traces.png
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "viz"))

import signatures as S  # noqa: E402
import segmentation as G  # noqa: E402
from feature_lib import FAMILIES, compute_window  # noqa: E402
from ablate_families import archs, grouped_cv, task_labels  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TRANSITION_ACTS = ("entering", "exiting", "sit_to_stand", "stand_to_sit")


def fit_ctx():
    from extract_features import fit_ctx as fc
    return fc(4.0)  # deployment-window PCA context for event features


# ------------------------------------------------------------- structure study
def structure_study(labels):
    """On transition trials: how many active segments / change points / HMM
    states are found, and where do boundaries land (fraction of trial)?"""
    rows = []
    for tid, lab in sorted(labels.items()):
        if lab["split"] != "train" or (lab["activity"] or "") not in TRANSITION_ACTS:
            continue
        a = S.trial_arrays(tid)
        mi = S.motion_intensity(a["amp"], a["mask"])
        _, segs, thr = G.adaptive_segments(mi)
        series = G._series(a["amp"], a["mask"])
        cps = G.change_points(series, max_k=4)
        dur = len(mi) / S.FS
        hmm = G.TinyHMM(n_states=3).fit(series)
        z = hmm.viterbi(series)
        state_segs = G.segments_from_states(z)
        rows.append({
            "trial": tid, "activity": lab["activity"], "dur_s": round(dur, 2),
            "mi_thr": round(float(thr), 5),
            "active_segments": [(round(s, 2), round(e, 2)) for s, e in segs],
            "active_frac": round(float(sum(e - s for s, e in segs) / dur), 3),
            "change_points_frac": [round(c / len(mi), 3) for c in cps],
            "hmm_states": len(set(z)),
            "hmm_segments": [(round(s, 2), round(e, 2), st) for s, e, st in state_segs
                             if e - s >= 0.2][:12],
        })
    return rows


# ------------------------------------------------------- event classification
def event_features(labels, ctx, min_len_s=0.4, max_len_s=8.0):
    """Segment each single-person train trial; features per active segment.
    Long active segments are chopped into <= max_len_s pieces at quiet local
    minima so segments stay event-sized."""
    X, y_act, y_cls3, grp, spans = [], [], [], [], []
    for tid, lab in sorted(labels.items()):
        if lab["split"] != "train" or not lab["activity"]:
            continue
        a = S.trial_arrays(tid)
        mi = S.motion_intensity(a["amp"], a["mask"])
        _, segs, _ = G.adaptive_segments(mi)
        min_len = int(min_len_s * S.FS)
        max_len = int(max_len_s * S.FS)
        pieces = []
        for s, e in segs:
            i0, i1 = int(s * S.FS), int(e * S.FS)
            while i1 - i0 > max_len:
                # chop at local MI minimum in the middle third
                lo = i0 + (i1 - i0) // 3
                hi = i0 + 2 * (i1 - i0) // 3
                cut = lo + int(np.argmin(np.nan_to_num(mi[lo:hi], nan=np.inf)))
                if cut - i0 >= min_len:
                    pieces.append((i0, cut))
                i0 = cut
            if i1 - i0 >= min_len:
                pieces.append((i0, i1))
        for i0, i1 in pieces:
            if a["mask"][i0:i1].mean() < 0.7:
                continue
            v, names = compute_window(a["amp"][i0:i1], a["phase_uw"][i0:i1],
                                      a["phase_adj"][i0:i1], a["mask"][i0:i1],
                                      ctx, list(FAMILIES.keys()))
            X.append(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0))
            y_act.append(lab["activity"])
            y_cls3.append(lab["cls3"] or "")
            grp.append(tid)
            spans.append((tid, round(i0 / S.FS, 2), round(i1 / S.FS, 2)))
    return (np.asarray(X, dtype=np.float32), np.asarray(y_act),
            np.asarray(y_cls3), np.asarray(grp), spans)


def fixed_window_reference():
    d = np.load(os.path.join(HERE, "features-4.0s.npz"), allow_pickle=False)
    return d


def main():
    _, labels = S.load()
    ctx = fit_ctx()
    report = {"schema": "phantom-segmentation-v1"}

    print("== structure study (transition trials) ==")
    rows = structure_study(labels)
    report["structure"] = rows
    for r in rows:
        print(f"{r['trial']} {r['activity']}: {len(r['active_segments'])} active segs, "
              f"cps@{r['change_points_frac']}, hmm_states={r['hmm_states']}")

    print("== event-based features ==")
    X, y_act, y_cls3, grp, spans = event_features(labels, ctx)
    print(f"{len(X)} event segments from {len(set(grp))} trials")
    report["event_segments"] = {"count": int(len(X)), "trials": len(set(grp))}
    np.savez_compressed(os.path.join(HERE, "events.npz"), X=X, y_activity=y_act,
                        y_cls3=y_cls3, group=grp,
                        spans=np.asarray([list(s) for s in spans], dtype=object))

    report["classification"] = {}
    print("== event classification: fine / cls3 ==")
    for task, yy in (("fine", y_act), ("cls3", y_cls3)):
        sel = yy != ""
        for arch in archs():
            res, _ = grouped_cv(X[sel], yy[sel], grp[sel], arch)
            if res:
                report["classification"][f"event/{task}/{arch}"] = res
                print(f"event/{task}/{arch}: ba={res['balanced_acc']} "
                      f"(n={res['n_windows']}, splits={res['n_splits']}, "
                      f"dropped={res['dropped_lt2_trials']})")

    # fixed-window reference on the same label subsets
    d = fixed_window_reference()
    for task in ("fine", "cls3"):
        yy = d["y_activity"].astype(str) if task == "fine" else d["y_cls3"].astype(str)
        sel = yy != ""
        res, _ = grouped_cv(d["X"][sel], yy[sel], d["group"][sel], "logreg")
        if res:
            report["classification"][f"fixed4s/{task}/logreg"] = res
            print(f"fixed4s/{task}/logreg: ba={res['balanced_acc']}")

    with open(os.path.join(HERE, "segmentation-report.json"), "w") as fh:
        json.dump(report, fh, indent=1)

    # figure: MI traces with segments for up to 6 transition trials
    fig, axes = plt.subplots(3, 2, figsize=(13, 9), constrained_layout=True)
    shown = 0
    for tid, lab in sorted(labels.items()):
        if lab["split"] != "train" or (lab["activity"] or "") not in TRANSITION_ACTS:
            continue
        if shown >= 6:
            break
        a = S.trial_arrays(tid)
        mi = np.nan_to_num(S.motion_intensity(a["amp"], a["mask"]), nan=0.0)
        t = np.arange(len(mi)) / S.FS
        _, segs, thr = G.adaptive_segments(mi)
        hmm = G.TinyHMM(n_states=3).fit(G._series(a["amp"], a["mask"]))
        z = hmm.viterbi(G._series(a["amp"], a["mask"]))
        ax = axes[shown // 2, shown % 2]
        ax.plot(t, mi, lw=0.7, color="k", label="MI")
        ax.axhline(thr, color="gray", ls=":", lw=0.8)
        for s, e in segs:
            ax.axvspan(s, e, color="tab:red", alpha=0.25)
        for c in np.where(np.diff(z) != 0)[0]:
            ax.axvline(c / S.FS, color="tab:blue", ls="--", lw=0.8)
        ax.set_title(f"{tid} {lab['activity']} (red=adaptive, blue=HMM breaks)", fontsize=9)
        ax.set_xlabel("s")
        shown += 1
    for k in range(shown, 6):
        axes[k // 2, k % 2].axis("off")
    out = os.path.join(HERE, "..", "viz", "seg-traces.png")
    fig.savefig(out, dpi=110)
    print("wrote segmentation-report.json and viz/seg-traces.png")


if __name__ == "__main__":
    main()
