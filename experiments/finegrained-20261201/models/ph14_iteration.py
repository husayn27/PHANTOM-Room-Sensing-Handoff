#!/usr/bin/env python3
"""Ph14: failure-analysis iteration on the weakest classes (sitting/standing).

Ph13 reset the playing field: the only supported base is 1s/shipped/logreg with
win_l2 (candidate F, paired +.034). Weakest classes: sitting/standing (statics,
position-confounded) and entering (data floor - skipped).

Hypothesis: win_l2 strips path gain, but statics at different spots differ
partly in gain (position information) and in micro-motion level. Add three
gain/micro-motion dims computed from raw amplitude per 1s window:
  log_gain_mean  mean amplitude over the window (log)
  gain_cv        per-timestep mean-gain coefficient of variation
  still_frac     fraction of timesteps with |d(mean amp)| < 0.05 * window std
Evaluation: paired-by-seed grouped CV vs F and vs CTRL@1s (the Ph13 protocol).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.join(HERE, "..", "eval")
sys.path.insert(0, EVAL)
sys.path.insert(0, HERE)
from ph11_adaptation import build  # noqa: E402
from ph13_evaluation import oof, logreg  # noqa: E402
import feature_lib as fl  # noqa: E402

FEAT = os.path.join(HERE, "..", "features")


def extra_dims(d, scale, indices):
    """gain/micro-motion dims for the same windows as features-<scale>.npz."""
    Xw = d["Xw"][indices].astype(np.float64)  # raw amp windows
    gm = Xw.mean(axis=(1, 2))
    gt = Xw.mean(axis=2)                       # per-timestep mean gain
    gcv = gt.std(axis=1) / (gt.mean(axis=1) + 1e-9)
    dst = np.abs(np.diff(gt, axis=1))
    still = (dst < 0.05 * gt.std(axis=1, keepdims=True)).mean(axis=1)
    return np.stack([np.log10(gm + 1e-6), gcv, still], axis=1)


def main():
    d = np.load(os.path.join(FEAT, "features-1.0s.npz"), allow_pickle=False)
    names = [str(n) for n in d["names"]]
    cols = np.array([i for i, n in enumerate(names) if n.startswith("shipped.")])
    act = d["y_activity"].astype(str)
    g = d["group"].astype(str)
    sel = act != ""
    y, gg = act[sel], g[sel]
    classes = np.unique(y)
    tc = {c: len(set(gg[y == c])) for c in classes}
    keep = np.isin(y, [c for c in classes if tc[c] >= 2])
    # win_l2 base features via build(); align window indices
    Xw_all, y_all, g_all = build(1.0, "win_l2")
    m = y_all != ""
    Xw_all, y_all, g_all = Xw_all[m], y_all[m], g_all[m]
    keep2 = np.isin(y_all, [c for c in tc if tc[c] >= 2])
    Xf, yf, gf = Xw_all[keep2], y_all[keep2], g_all[keep2]
    # extra dims from raw windows: same iteration/slicing as ph11.build("none")
    import signatures as S  # noqa: E402
    _d, labels = S.load()
    n = int(1.0 * S.FS)
    hop = n // 2
    raws, ys2, gs2 = [], [], []
    for tid, lab in sorted(labels.items()):
        if lab["split"] != "train":
            continue
        a = S.trial_arrays(tid)
        amp, mask = a["amp"].astype(np.float64), a["mask"]
        for s in range(0, len(amp) - n + 1, hop):
            if mask[s:s + n].mean() < 0.9:
                continue
            raws.append(amp[s:s + n])
            ys2.append(lab["activity"] or "")
            gs2.append(tid)
    ys2, gs2 = np.asarray(ys2), np.asarray(gs2)
    m2 = ys2 != ""
    Xs, ys2, gs2 = np.stack(raws)[m2], ys2[m2], gs2[m2]
    keep3 = np.isin(ys2, [c for c in tc if tc[c] >= 2])
    Xs = Xs[keep3]
    assert list(ys2[keep3]) == list(yf) and list(gs2[keep3]) == list(gf), \
        "window alignment mismatch between build() and raw slicing"
    Xextra = extra_dims({"Xw": Xs}, 1.0, np.arange(len(Xs)))
    Xplus = np.hstack([Xf, Xextra])
    assert Xplus.shape[0] == Xf.shape[0]

    # one canonical permutation applied to every aligned array
    order = np.argsort(np.array([f"{t}:{i:07d}" for i, t in enumerate(gf)]))
    Xf, yf, gf = Xf[order], yf[order], gf[order]
    Xplus = Xplus[order]

    # control: 1s shipped logreg raw (Ph13 CTRL@1s)
    Xc, yc, gc = build(1.0, "none")
    m3 = yc != ""
    Xc, yc, gc = Xc[m3], yc[m3], gc[m3]
    keepc = np.isin(yc, [c for c in tc if tc[c] >= 2])
    Xc, yc, gc = Xc[keepc], yc[keepc], gc[keepc]
    orderc = np.argsort(np.array([f"{t}:{i:07d}" for i, t in enumerate(gc)]))
    Xc, yc, gc = Xc[orderc], yc[orderc], gc[orderc]

    out = {"schema": "phantom-ph14-v1", "seeds": {}}
    res = {"CTRL": [], "F": [], "F_plus": []}
    per_class = {}
    for seed in range(5):
        ba_c, _ = oof(Xc, yc, gc, logreg, seed=seed, shuffled=True)
        ba_f, rec_f = oof(Xf, yf, gf, logreg, seed=seed, shuffled=True)
        ba_p, rec_p = oof(Xplus, yf, gf, logreg, seed=seed, shuffled=True)
        res["CTRL"].append(ba_c)
        res["F"].append(ba_f)
        res["F_plus"].append(ba_p)
        per_class[seed] = {"F": rec_f, "F_plus": rec_p}
        print(f"seed {seed}: CTRL={ba_c} F={ba_f} F+={ba_p}")
    summ = {}
    for k in res:
        summ[k] = {"seeds": res[k], "mean": round(float(np.mean(res[k])), 4),
                   "std": round(float(np.std(res[k])), 4)}
    delta = [round(p - f, 4) for p, f in zip(res["F_plus"], res["F"])]
    summ["paired_F_plus_minus_F"] = {
        "deltas": delta, "mean": round(float(np.mean(delta)), 4),
        "seeds_better": int(sum(1 for x in delta if x > 0))}
    summ["paired_F_plus_minus_CTRL"] = {
        "deltas": [round(p - c, 4) for p, c in zip(res["F_plus"], res["CTRL"])],
        "mean": round(float(np.mean([p - c for p, c in
                                     zip(res["F_plus"], res["CTRL"])])), 4)}
    # statics recall movement (descriptive, per seed)
    stat = {c: {"F": round(float(np.mean([per_class[s]["F"].get(c, 0)
                                          for s in per_class])), 3),
                "F_plus": round(float(np.mean([per_class[s]["F_plus"].get(c, 0)
                                               for s in per_class])), 3)}
            for c in ("sitting", "standing", "entering")}
    out["summary"] = summ
    out["statics_recall_mean_over_seeds"] = stat
    with open(os.path.join(HERE, "ph14-results.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(summ, indent=1))
    print("statics:", stat)
    print("wrote ph14-results.json")


if __name__ == "__main__":
    main()
