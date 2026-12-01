#!/usr/bin/env python3
"""Ph3: render per-activity signal signatures + quantitative separability.

Outputs (experiments/finegrained-20261201/viz/):
  fig-activity-<name>.png      per-activity panel (heatmap, MI, spectrum, ACF)
  fig-pairs-1.png / fig-pairs-2.png   named comparison overlays
  fig-embeddings.png           PCA + t-SNE of window signatures (train split)
  fig-corr-var.png             per-class correlation matrices + variance profiles
  fig-scalogram.png            Morlet scalogram samples (walking vs hand_waving)
  separability.json / SEPARABILITY.md

Substitution note: UMAP and PyWavelets are not installed; embeddings use
PCA + t-SNE (sklearn), scalograms use an in-repo complex-Morlet CWT.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import signatures as S

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = HERE

SINGLE = ["standing", "sitting", "squatting", "bending", "walking", "fast_walking",
          "hand_waving", "raising_hand", "entering", "exiting", "sit_to_stand"]
PAIRS = [
    ("walking", "hand_waving", "Walking vs hand waving"),
    ("walking", "fast_walking", "Walking vs fast walking"),
    ("sitting", "standing", "Sitting vs standing"),
    ("walking", "both_walking", "One vs two walking"),
    ("standing", "both_standing", "One vs two standing"),
    ("both_standing", "one_standing_one_walking", "Both static vs mixed"),
    ("bending", "squatting", "Bending vs squatting"),
    ("entering", "exiting", "Entering vs exiting"),
    ("sit_to_stand", "stand_to_sit", "Sit-to-stand vs stand-to-sit"),
]


def class_of(lab):
    return lab["activity"] or lab["two_person_activity"] or lab["occ"]


def windows_by_class(split="train"):
    _, labels = S.load()
    by = {}
    for tid, lab in sorted(labels.items()):
        if lab["split"] != split:
            continue
        cls = class_of(lab)
        if cls in ("EMPTY",):
            continue
        for start, amp, pa, m in S.iter_windows(tid):
            sig = S.window_signature(amp, pa, m)
            if sig is None:
                continue
            by.setdefault(cls, []).append((tid, start, sig))
    return by


def fig_activity(cls, trials):
    _, labels = S.load()
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    fig.suptitle(f"Signal signature — {cls} ({len(trials)} train trials)")
    first = S.trial_arrays(trials[0])
    a, m = first["amp"], first["mask"]
    amp_plot = np.where(m[:, None], a, np.nan)
    im = axes[0, 0].imshow(amp_plot.T, aspect="auto", origin="lower",
                           extent=[0, len(a) / S.FS, -28, 28], cmap="viridis")
    axes[0, 0].set_title(f"Amplitude heatmap ({trials[0]})")
    axes[0, 0].set_xlabel("s"); axes[0, 0].set_ylabel("subcarrier")
    fig.colorbar(im, ax=axes[0, 0], shrink=0.8)
    ph = np.where(m[:, None], first["phase_adj"], np.nan)
    im2 = axes[0, 1].imshow(ph.T, aspect="auto", origin="lower",
                            extent=[0, len(a) / S.FS, 0, ph.shape[1]], cmap="twilight")
    axes[0, 1].set_title("Adjacent-carrier phase diff (same packet)")
    axes[0, 1].set_xlabel("s"); axes[0, 1].set_ylabel("carrier pair")
    fig.colorbar(im2, ax=axes[0, 1], shrink=0.8)
    ax_mi, ax_sp, ax_ac = axes[0, 2], axes[1, 0], axes[1, 1]
    for tid in trials[:4]:
        ar = S.trial_arrays(tid)
        mi = S.motion_intensity(ar["amp"], ar["mask"])
        ax_mi.plot(np.arange(len(mi)) / S.FS, mi, alpha=0.8, label=tid, lw=0.9)
        fr, mag = S.spectrum(mi)
        if len(fr):
            ax_sp.plot(fr, mag / (mag.sum() + 1e-12), alpha=0.85, label=tid, lw=1.1)
        ac = S.autocorr(mi, max_lag=int(3 * S.FS))
        if len(ac):
            ax_ac.plot(np.arange(len(ac)) / S.FS, ac, alpha=0.85, label=tid, lw=1.1)
    ax_mi.set_title("Motion intensity (repeat trials overlaid)")
    ax_mi.set_xlabel("s"); ax_mi.legend(fontsize=7)
    ax_sp.set_title("MI spectrum (Nyquist 10 Hz)")
    ax_sp.set_xlabel("Hz"); ax_sp.set_xlim(0, 10)
    ax_ac.set_title("MI autocorrelation")
    ax_ac.set_xlabel("lag s"); ax_ac.set_ylim(-0.4, 1.02)
    prof_ax = axes[1, 2]
    for tid in trials[:4]:
        ar = S.trial_arrays(tid)
        prof_ax.plot(np.arange(-28, 29)[list(range(28)) + list(range(28, 56))],
                     S.subcarrier_var_profile(ar["amp"], ar["mask"]), alpha=0.85,
                     label=tid, lw=1.1)
    prof_ax.set_title("Subcarrier amplitude variance")
    prof_ax.set_xlabel("subcarrier (index order)"); prof_ax.legend(fontsize=7)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    path = os.path.join(OUT, f"fig-activity-{cls}.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def fig_pairs(pairs, fname, title):
    fig, axes = plt.subplots(len(pairs), 2, figsize=(13, 3.2 * len(pairs)))
    fig.suptitle(title)
    if len(pairs) == 1:
        axes = [axes]
    _, labels = S.load()
    for row, (ca, cb, name) in enumerate(pairs):
        for col, cls in enumerate((ca, cb)):
            tids = [t for t, l in sorted(labels.items())
                    if l["split"] == "train" and class_of(l) == cls][:3]
            for tid in tids:
                ar = S.trial_arrays(tid)
                mi = S.motion_intensity(ar["amp"], ar["mask"])
                fr, mag = S.spectrum(mi)
                if len(fr):
                    axes[row][0].plot(fr, mag / (mag.sum() + 1e-12), alpha=0.8,
                                      label=f"{cls} {tid}", lw=1.0,
                                      color=f"C{col}", linestyle="-" if tid == tids[0] else "--")
                axes[row][1].hist(mi[~np.isnan(mi)], bins=60, density=True, alpha=0.45,
                                  color=f"C{col}", label=f"{cls}" if tid == tids[0] else None)
        axes[row][0].set_title(f"{name} — MI spectrum")
        axes[row][0].set_xlim(0, 10); axes[row][0].legend(fontsize=6)
        axes[row][1].set_title(f"{name} — MI density")
        axes[row][1].legend(fontsize=7)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    path = os.path.join(OUT, fname)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def fig_embeddings(by):
    cls_order = sorted(by)
    X, y, g = [], [], []
    for cls in cls_order:
        for tid, _, sig in by[cls]:
            X.append(sig); y.append(cls_order.index(cls)); g.append(tid)
    X = StandardScaler().fit_transform(np.asarray(X))
    y = np.asarray(y)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    P = PCA(n_components=2).fit_transform(X)
    perp = max(5, min(30, (len(X) - 1) // 4))
    T = TSNE(n_components=2, perplexity=perp, random_state=0, init="pca").fit_transform(X)
    for ax, Z, name in ((axes[0], P, "PCA"), (axes[1], T, f"t-SNE (perp {perp})")):
        for i, cls in enumerate(cls_order):
            sel = y == i
            ax.scatter(Z[sel, 0], Z[sel, 1], s=9, alpha=0.65, label=f"{cls} (n={sel.sum()})")
        ax.set_title(f"{name} — window signatures, train split")
        ax.legend(fontsize=6, markerscale=1.6, loc="upper right")
    fig.tight_layout()
    path = os.path.join(OUT, "fig-embeddings.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def fig_corr_var(by):
    _, labels = S.load()
    wanted = ["standing", "sitting", "walking", "fast_walking", "hand_waving", "both_walking"]
    fig, axes = plt.subplots(2, len(wanted) + 1, figsize=(17, 6.4))
    for j, cls in enumerate(wanted):
        tids = [t for t, l in sorted(labels.items())
                if l["split"] == "train" and class_of(l) == cls][:3]
        if not tids:
            axes[0, j].axis("off"); continue
        mats, profs = [], []
        for tid in tids:
            ar = S.trial_arrays(tid)
            mats.append(S.amp_corr(ar["amp"], ar["mask"]))
            profs.append(S.subcarrier_var_profile(ar["amp"], ar["mask"]))
        im = axes[0, j].imshow(np.mean(mats, axis=0), vmin=-1, vmax=1, cmap="RdBu_r")
        axes[0, j].set_title(cls, fontsize=9)
        axes[0, j].set_xticks([]); axes[0, j].set_yticks([])
        for pr in profs:
            axes[1, j].plot(pr, lw=1.0, alpha=0.8)
        axes[1, j].set_title(f"{cls} var profile", fontsize=9)
    axes[0, -1].axis("off")
    fig.colorbar(im, ax=axes[0, -1], fraction=0.8)
    axes[1, -1].axis("off")
    fig.suptitle("Amplitude correlation matrices (trial-mean) and subcarrier variance")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    path = os.path.join(OUT, "fig-corr-var.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def fig_scalogram():
    _, labels = S.load()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    for ax, cls in zip(axes, ("walking", "hand_waving")):
        tid = [t for t, l in sorted(labels.items())
               if l["split"] == "train" and class_of(l) == cls][0]
        ar = S.trial_arrays(tid)
        mi = S.motion_intensity(ar["amp"], ar["mask"])
        freqs, C = S.scalogram(mi)
        im = ax.imshow(C, aspect="auto", origin="lower",
                       extent=[0, len(mi) / S.FS, freqs[0], freqs[-1]], cmap="magma")
        ax.set_title(f"Morlet scalogram of MI — {cls} ({tid})")
        ax.set_xlabel("s"); ax.set_ylabel("Hz")
        fig.colorbar(im, ax=ax, shrink=0.85)
    path = os.path.join(OUT, "fig-scalogram.png")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def probe_auc(X, y, g):
    n_trials = len(set(g))
    if n_trials < 4:
        return None, 0
    skf = GroupKFold(n_splits=min(3, n_trials))
    scores = np.full(len(y), np.nan)
    for tr, te in skf.split(X, y, g):
        if len(set(y[tr])) < 2:
            continue
        clf = LogisticRegression(max_iter=2000, C=0.5)
        clf.fit(StandardScaler().fit_transform(X[tr]), y[tr])
        scores[te] = clf.predict_proba(StandardScaler().fit(X[tr]).transform(X[te]))[:, 1]
    ok = ~np.isnan(scores)
    if ok.sum() < 8 or len(set(y[ok])) < 2:
        return None, n_trials
    return float(roc_auc_score(y[ok], scores[ok])), n_trials


def separability(by):
    out = {"schema": "phantom-separability-v1", "split": "train",
           "probe": "logistic regression on 23-d window signatures, grouped-by-trial CV AUC",
           "pairs": {}, "matrix_note": "AUC 0.5 = inseparable by this probe"}
    for ca, cb, name in PAIRS:
        if ca not in by or cb not in by:
            out["pairs"][name] = {"status": "no data (class not recorded)"}
            continue
        X = np.asarray([s for _, _, s in by[ca]] + [s for _, _, s in by[cb]])
        y = np.asarray([0] * len(by[ca]) + [1] * len(by[cb]))
        g = [t for t, _, _ in by[ca]] + [t for t, _, _ in by[cb]]
        auc, nt = probe_auc(X, y, g)
        out["pairs"][name] = {"classes": [ca, cb], "probe_auc": auc,
                              "windows": [len(by[ca]), len(by[cb])],
                              "trials": [len({t for t, _, _ in by[ca]}),
                                         len({t for t, _, _ in by[cb]})],
                              "reading": ("separable" if auc and auc >= 0.9
                                          else "partly separable" if auc and auc >= 0.75
                                          else "weak" if auc else "insufficient trials")}
    # within-class repeat consistency vs between-class
    cent = {c: np.mean([s for _, _, s in v], axis=0) for c, v in by.items()}
    within, between = [], []
    for c, v in by.items():
        per_trial = {}
        for tid, _, s in v:
            per_trial.setdefault(tid, []).append(s)
        tmeans = [np.mean(x, axis=0) for x in per_trial.values()]
        for tm in tmeans:
            within.append(np.corrcoef(tm, cent[c])[0, 1])
            for c2, ce in cent.items():
                if c2 != c:
                    between.append(np.corrcoef(tm, ce)[0, 1])
    out["repeat_consistency"] = {
        "within_class_corr_mean": float(np.nanmean(within)),
        "between_class_corr_mean": float(np.nanmean(between)),
        "separation_margin": float(np.nanmean(within) - np.nanmean(between))}
    return out


def main():
    _, labels = S.load()
    paths = []
    for cls in SINGLE:
        tids = [t for t, l in sorted(labels.items())
                if l["split"] == "train" and class_of(l) == cls]
        if tids:
            paths.append(fig_activity(cls, tids))
    paths.append(fig_pairs(PAIRS[:5], "fig-pairs-1.png", "Named comparisons (1/2)"))
    paths.append(fig_pairs(PAIRS[5:], "fig-pairs-2.png", "Named comparisons (2/2)"))
    by = windows_by_class()
    paths.append(fig_embeddings(by))
    paths.append(fig_corr_var(by))
    paths.append(fig_scalogram())
    sep = separability(by)
    with open(os.path.join(OUT, "separability.json"), "w") as fh:
        json.dump(sep, fh, indent=1)
    md = ["# Ph3 — Quantitative activity separability (train split, grouped-by-trial)", ""]
    md.append(f"Probe: {sep['probe']}. Windows per class from 4 s / 2 s hop, mask >= 0.9.")
    md.append("")
    md.append("| Comparison | AUC | Windows | Trials | Reading |")
    md.append("|---|---|---|---|---|")
    for name, r in sep["pairs"].items():
        if "probe_auc" in r and r["probe_auc"] is not None:
            md.append(f"| {name} | {r['probe_auc']:.3f} | {r['windows']} | {r['trials']} | {r['reading']} |")
        else:
            md.append(f"| {name} | — | {r.get('windows', '—')} | {r.get('trials', '—')} | {r['reading'] if 'reading' in r else r['status']} |")
    rc = sep["repeat_consistency"]
    md += ["", f"Repeat consistency: within-class trial-signature corr {rc['within_class_corr_mean']:.3f} "
           f"vs between-class {rc['between_class_corr_mean']:.3f} (margin {rc['separation_margin']:.3f}).", ""]
    md.append("Honest caveat: the probe measures separability of 23 hand-picked signature "
              "features, not of raw CSI; a high AUC is necessary-not-sufficient evidence "
              "that the activity is learnable.")
    with open(os.path.join(OUT, "SEPARABILITY.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("figures:", [os.path.basename(p) for p in paths])
    print(json.dumps(sep, indent=1)[:1200])


if __name__ == "__main__":
    main()
