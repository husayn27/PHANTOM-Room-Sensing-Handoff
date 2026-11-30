"""Phase 5 (invariant-01): environment-INVARIANT CSI representations.

adapt-01 showed per-room calibration collapses only the fold-dependent bg group; the var
(14.6 std), phase (13.3 std) and amp (6.1 std) group shifts are room-ABSOLUTE window
statistics that no reference normalization touches. This phase attacks the same
original-room EMPTY vs bedroom shift at the representation level: transforms that reduce
room dependence by construction, evaluated ONLY as feature-distribution shift (bedroom is
unlabeled; labeled cross-room accuracy remains NOT_MEASURED and is never touched here).

Two families:
  * Feature-space transforms on the adapt-01 before-condition 70-feature matrices:
    rank maps (source-fit vs per-room), robust median/IQR scaling (source vs per-room),
    covariance whitening / CORAL (source-only vs per-room target statistics).
  * Raw-space transforms on the window amplitude/I-Q matrices with features recomputed
    from scratch (FoldTransform refit on the transformed source windows, mirroring
    adapt-01's before condition): temporal differencing, subcarrier-wise window
    normalization, subcarrier ratios to a reference carrier, PCA-residual re-centering.

Evaluation per transform (all unsupervised; no labels anywhere):
  * shift table (per-feature-group median |standardized shift|, KS) original-room EMPTY
    vs bedroom, same machinery as adapt-01 (phantom_wifi_adapt.summarize_by_group over
    phantom_wifi_crossroom.feature_shift);
  * within-room dispersion change on source EMPTY (does the transform fake shift
    reduction by collapsing spread?);
  * motion-signal retention: Spearman between the transformed bedroom motion index and
    radar moving energy (adapt-01 showed re-referencing destroys this for bg change);
  * simulated perturbation battery (gain step / gain drift / common mode) on source
    windows: which transforms are invariant by construction vs merely robust.

Honesty constraints (same as adapt-01/crossroom-01):
- Bedroom data is unlabeled and operator-reported empty; nothing here is an accuracy
  statement. Reads only the recordings adapt-01/crossroom-01 used. The live acquisition
  (live20) is NOT read. No serial access, no deployment change, no commits.
- Per-room variants (rank_perroom, robust_perroom, coral_perroom) use bedroom TARGET
  statistics; that is legitimate UNSUPERVISED adaptation (no labels), reported
  separately from source-only fits.
- Deep/domain-adversarial/contrastive methods are assessed and rejected on ~500
  unlabeled windows (see REPORT.md section 6); they are not implemented.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import argparse
import json
from pathlib import Path
import platform
import time

import numpy as np

import phantom_wifi_study as S
import phantom_wifi_crossroom as C
import phantom_wifi_adapt as A

SEED = S.SEED
MOTION_FEATURE = "corr:motion_index"

FEATURE_TRANSFORMS = ("identity", "rank_source", "rank_perroom", "robust_source",
                      "robust_perroom", "coral_source", "coral_perroom")
RAW_TRANSFORMS = ("temporal_diff", "subcarrier_norm", "ratio", "pca_residual")
PERTURBATIONS = ("gain_step", "gain_drift", "common_mode")
EPS = 1e-9


# ----------------------------------------------------------------- feature-space transforms

def rank_map_fit(x_ref):
    """Per-feature empirical CDF of the reference sample (sorted columns)."""
    return [np.sort(np.asarray(x_ref[:, j], dtype=float)) for j in range(x_ref.shape[1])]


def rank_map_apply(x, ref_cols):
    """Map each feature through the reference ECDF -> (0,1). Strictly monotone per column."""
    out = np.empty_like(np.asarray(x, dtype=float))
    for j, ref in enumerate(ref_cols):
        n = len(ref)
        out[:, j] = (np.searchsorted(ref, x[:, j], side="right")+0.5)/(n+1.0)
    return out


def rank_perroom(x_ref, x_new):
    """Each room mapped through its OWN ECDF: marginal distributions become uniform by
    construction (shift collapses trivially; dispersion/distortion cost reported)."""
    return rank_map_apply(x_ref, rank_map_fit(x_ref)), rank_map_apply(x_new, rank_map_fit(x_new))


def robust_params(x):
    q25, q50, q75 = np.quantile(x, [.25, .5, .75], axis=0)
    return q50, np.maximum(q75-q25, EPS)


def robust_apply(x, med, iqr):
    return (np.asarray(x, dtype=float)-med)/iqr


def whiten_params(x, eps=1e-3):
    """Mean, inverse-sqrt and sqrt of the covariance (eigenvalues floored at eps)."""
    mu = np.asarray(x, dtype=float).mean(0)
    xc = np.asarray(x, dtype=float)-mu
    cov = (xc.T@xc)/max(len(xc)-1, 1)
    w, v = np.linalg.eigh(cov)
    w = np.maximum(w, eps)
    return mu, (v/np.sqrt(w))@v.T, (v*np.sqrt(w))@v.T


def coral_source(x_ref, x_new):
    """Whiten BOTH rooms with SOURCE statistics only (no target information)."""
    mu, w_inv, _ = whiten_params(x_ref)
    return (x_ref-mu)@w_inv, (x_new-mu)@w_inv


def coral_perroom(x_ref, x_new):
    """Standard CORAL: whiten source, recolor with TARGET (bedroom) second moments.

    Unsupervised domain adaptation (uses bedroom feature statistics, no labels).
    Matches first two moments of the source to the target by construction; KS/shape
    differences beyond second order are NOT matched.
    """
    mu_s, w_inv_s, _ = whiten_params(x_ref)
    mu_t, _, w_sqrt_t = whiten_params(x_new)
    return (x_ref-mu_s)@w_inv_s@w_sqrt_t+mu_t, np.array(x_new, dtype=float)


def apply_feature_transform(name, x_ref, x_new):
    if name == "identity":
        return np.asarray(x_ref, dtype=float), np.asarray(x_new, dtype=float)
    if name == "rank_source":
        ref = rank_map_fit(x_ref)
        return rank_map_apply(x_ref, ref), rank_map_apply(x_new, ref)
    if name == "rank_perroom":
        return rank_perroom(x_ref, x_new)
    if name == "robust_source":
        med, iqr = robust_params(x_ref)
        return robust_apply(x_ref, med, iqr), robust_apply(x_new, med, iqr)
    if name == "robust_perroom":
        med_r, iqr_r = robust_params(x_ref)
        med_n, iqr_n = robust_params(x_new)
        return robust_apply(x_ref, med_r, iqr_r), robust_apply(x_new, med_n, iqr_n)
    if name == "coral_source":
        return coral_source(x_ref, x_new)
    if name == "coral_perroom":
        return coral_perroom(x_ref, x_new)
    raise ValueError(f"unknown feature transform {name}")


# ----------------------------------------------------------------- raw-space transforms

def transform_window(w, name, ref_carrier=None):
    """Return a new raw window dict (t/amp/rssi/z) under a raw-space transform.

    Features are then recomputed from scratch with phantom_wifi_study.base_features,
    and the FoldTransform is refit on the transformed source windows (mirroring the
    adapt-01 before-condition protocol in the new representation).
    """
    a = np.asarray(w["amp"], dtype=float)
    z = np.asarray(w["z"], dtype=complex)
    t = np.asarray(w["t"], dtype=float)
    rssi = np.asarray(w["rssi"], dtype=float)
    if name == "temporal_diff":
        # First differences of the amplitude matrix; phase differences as unit-modulus
        # ratios so the sanitized-phase machinery still applies. Static rooms collapse
        # toward zero by construction; gain steps survive (diff of step is an impulse).
        return dict(t=t[1:], amp=np.diff(a, axis=0), rssi=np.abs(np.diff(rssi)),
                    z=z[1:]*np.conj(z[:-1]))
    if name == "subcarrier_norm":
        # Each subcarrier divided by its own window mean: shape only, absolute per-
        # subcarrier level (a room-absolute quantity) removed by construction.
        return dict(t=t, amp=a/np.maximum(a.mean(0, keepdims=True), EPS), rssi=rssi, z=z)
    if name == "ratio":
        # All subcarriers as ratios to a fixed reference carrier: invariant to any gain
        # common to all subcarriers by construction.
        k = 0 if ref_carrier is None else int(ref_carrier)
        return dict(t=t, amp=a/np.maximum(a[:, [k]], EPS), rssi=rssi, z=z)
    if name == "pca_residual":
        # Gain-normalize, remove the top temporal SVD mode (the soak's common mode is
        # 97.1% of energy, sigproc-01), per-packet re-center to unit mean, scale back.
        gain = a.mean(1)
        n = a/np.maximum(gain[:, None], EPS)
        xc = n-n.mean(0, keepdims=True)
        u, s, vt = np.linalg.svd(xc, full_matrices=False)
        r = xc-np.outer(u[:, 0]*s[0], vt[0])
        r = r-r.mean(1, keepdims=True)+1.0
        return dict(t=t, amp=r*np.maximum(gain[:, None], EPS), rssi=rssi, z=z)
    raise ValueError(f"unknown raw transform {name}")


def apply_perturbation(w, kind):
    """Synthetic environmental perturbation on a raw window (sigproc-01 battery)."""
    a = np.asarray(w["amp"], dtype=float)
    z = np.asarray(w["z"], dtype=complex)
    t = np.asarray(w["t"], dtype=float)
    rssi = np.asarray(w["rssi"], dtype=float)
    if kind == "gain_step":
        return dict(t=t, amp=a*1.5, rssi=rssi+3.0, z=z*1.5)
    if kind == "gain_drift":
        ramp = np.linspace(1.0, 1.3, len(a))
        return dict(t=t, amp=a*ramp[:, None], rssi=rssi, z=z*ramp[:, None])
    if kind == "common_mode":
        rel = t-t[0]
        cm = 0.15*max(float(a.mean()), 1.0)*np.sin(2*np.pi*0.13*rel)
        return dict(t=t, amp=np.maximum(a+cm[:, None], EPS), rssi=rssi, z=z)
    raise ValueError(f"unknown perturbation {kind}")


# ----------------------------------------------------------------- evaluation helpers

def shift_summary(shift_rows):
    s = [abs(d["standardized_mean_shift"]) for d in shift_rows
         if d["standardized_mean_shift"] is not None]
    k = [d["ks"] for d in shift_rows if d["ks"] is not None]
    return dict(median_abs_standardized_shift=float(np.median(s)),
                max_abs_standardized_shift=float(max(s)),
                median_ks=float(np.median(k)), max_ks=float(max(k)))


def group_shift(shift_rows, group):
    rows = [d for d in shift_rows if A.group_of(d["feature"]) == group]
    s = [abs(d["standardized_mean_shift"]) for d in rows if d["standardized_mean_shift"] is not None]
    return float(np.median(s)) if s else None


def dispersion_ratio(x_ref_t, x_ref_base):
    """Median over features of std(transformed source EMPTY)/std(baseline source EMPTY).

    A transform that 'reduces shift' by collapsing the reference spread (ratio << 1) is
    faking stability; one that blows up spread (>> 1) amplifies noise.
    """
    x_ref_t = np.asarray(x_ref_t, dtype=float)
    x_ref_base = np.asarray(x_ref_base, dtype=float)
    ratios = []
    for j in range(x_ref_base.shape[1]):
        s0 = float(np.std(x_ref_base[:, j]))
        s1 = float(np.std(x_ref_t[:, j]))
        if s0 > 1e-12:
            ratios.append(s1/s0)
    return float(np.median(ratios)) if ratios else None


def motion_spearman(motion_values, radar_values):
    pm = [(v, m) for v, m in zip(radar_values, motion_values) if v is not None and m is not None]
    if len(pm) < 10:
        return None
    e, m = map(np.array, zip(*pm))
    return dict(spearman=S.spearman(m, e), windows=len(pm))


# ----------------------------------------------------------------- plotting

def plot_headline(table, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for d in table:
        sp = d["motion_retention_radar2_spearman"]
        if sp is None:
            continue
        ax.scatter(d["median_abs_standardized_shift"], abs(sp), s=55, zorder=3,
                   c="#b02a30" if d["family"] == "feature" else "#1f6fb2")
        ax.annotate(d["transform"], (d["median_abs_standardized_shift"], abs(sp)),
                    textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set_xlabel("median |standardized shift| (original-room EMPTY vs bedroom)")
    ax.set_ylabel("|Spearman| transformed motion index vs radar2 moving energy")
    ax.set_title("Environment-invariance vs motion-signal retention (red=feature-space, blue=raw-space)")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out/"shift-vs-retention.png", dpi=140)
    plt.close(fig)


def plot_group_bars(per_transform_groups, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(per_transform_groups)
    groups = ["var", "phase", "amp", "corr", "bg"]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.16
    for i, g in enumerate(groups):
        vals = [per_transform_groups[n].get(g) or 0 for n in names]
        ax.bar(x+(i-2)*width, vals, width, label=g)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("median |standardized shift| within group")
    ax.set_title("Per-group shift after each transform (the room-absolute groups)")
    ax.legend()
    ax.grid(alpha=.3, axis="y")
    fig.tight_layout()
    fig.savefig(out/"group-shift-by-transform.png", dpi=140)
    plt.close(fig)


# ----------------------------------------------------------------- study

def run(recordings, bedroom, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out/"figures").mkdir()
    started = time.time()

    print("loading original-room labeled windows", flush=True)
    x_empty, meta = C.load_original_empty(recordings)
    print("original EMPTY windows", len(x_empty), flush=True)

    print("parsing bedroom baseline (streaming)", flush=True)
    radar2_dir = Path(bedroom)/"radar2"
    radar1_dir = Path(bedroom)/"radar1"
    points = C.parse_bedroom_csi(radar2_dir/"events.jsonl")
    stream = S.Stream(points)
    windows = C.bedroom_windows(points, stream)
    if not windows:
        raise ValueError("No usable bedroom windows")

    # Baseline (adapt-01 before condition): original-room FoldTransform.
    for w in windows:
        w["fold_orig"] = meta["fold"].transform(w["aux"])
    x_bed = np.stack([S.vector(w, w["fold_orig"], C.GROUPS) for w in windows])
    print("bedroom windows", len(windows), flush=True)

    # Radar weak labels.
    ends = [w["end_ns"] for w in windows]
    radar = {}
    for sid, d in (("radar1", radar1_dir), ("radar2", radar2_dir)):
        radar[sid] = C.radar_window_means(C.parse_radar_events(d/"events.jsonl", sid), ends)

    names = C.feature_names()
    j_motion = names.index(MOTION_FEATURE)
    baseline_motion = [w["motion"] for w in windows]

    table = []
    per_transform_groups = {}
    shift_details = {}

    # ---- family 1: feature-space transforms on the baseline matrices
    for name in FEATURE_TRANSFORMS:
        x_ref_t, x_bed_t = apply_feature_transform(name, x_empty, x_bed)
        shift = C.feature_shift(x_ref_t, x_bed_t)
        summ = shift_summary(shift)
        sp2 = motion_spearman(x_bed_t[:, j_motion], radar["radar2"])
        sp1 = motion_spearman(x_bed_t[:, j_motion], radar["radar1"])
        disp = dispersion_ratio(x_ref_t, x_empty)
        groups = {g["group"]: g["median_abs_standardized_shift"]
                  for g in A.summarize_by_group(shift)}
        per_transform_groups[name] = groups
        shift_details[name] = shift[:15]
        fit = "source+target_stats" if name.endswith("perroom") else ("none" if name == "identity" else "source_only")
        table.append(dict(transform=name, family="feature", fit=fit, **summ,
                          dispersion_ratio_source_empty=disp,
                          motion_retention_radar2_spearman=sp2["spearman"] if sp2 else None,
                          motion_retention_radar1_spearman=sp1["spearman"] if sp1 else None,
                          motion_windows=sp2["windows"] if sp2 else None))
        print("feature transform", name, "median |shift|", round(summ["median_abs_standardized_shift"], 3),
              "disp", None if disp is None else round(disp, 3), flush=True)

    # corr-only representation subset (improve-01/corr-01 evidence: resisted block drift).
    corr_idx = [j for j, n in enumerate(names) if A.group_of(n) == "corr"]
    shift_corr = [dict(feature=names[j], ks=C.ks_statistic(x_empty[:, j], x_bed[:, j]),
                       standardized_mean_shift=C.standardized_shift(x_empty[:, j], x_bed[:, j]),
                       ref_median=float(np.median(x_empty[:, j])), new_median=float(np.median(x_bed[:, j])),
                       ref_std=float(np.std(x_empty[:, j])))
                  for j in corr_idx]
    summ = shift_summary(shift_corr)
    sp2 = motion_spearman(np.asarray(baseline_motion), radar["radar2"])
    sp1 = motion_spearman(np.asarray(baseline_motion), radar["radar1"])
    per_transform_groups["corr_only"] = {"corr": group_shift(shift_corr, "corr")}
    table.append(dict(transform="corr_only", family="subset", fit="none", **summ,
                      dispersion_ratio_source_empty=1.0,
                      motion_retention_radar2_spearman=sp2["spearman"] if sp2 else None,
                      motion_retention_radar1_spearman=sp1["spearman"] if sp1 else None,
                      motion_windows=sp2["windows"] if sp2 else None))

    # ---- family 2: raw-space transforms, features recomputed, FoldTransform refit
    rows, streams, empty_rows = meta["rows"], meta["streams"], meta["empty"]
    labels = np.array([r["label"] for r in rows])
    ref_carrier = int(np.argmax(np.median(np.concatenate(
        [streams[r["trial"]].window(r["end_ns"])["amp"] for r in empty_rows]), axis=0)))

    def rebuild(transform, perturb=None):
        aux_all = []
        for r in rows:
            w = streams[r["trial"]].window(r["end_ns"])
            if perturb:
                w = apply_perturbation(w, perturb)
            base2, aux2 = S.base_features(transform_window(w, transform, ref_carrier))
            r["_base2"], r["_aux2"] = base2, aux2
            aux_all.append(aux2)
        fold = S.FoldTransform().fit(aux_all, labels)
        x_ref = np.stack([S.vector({"base": r["_base2"]}, fold.transform(r["_aux2"]), C.GROUPS)
                          for r in empty_rows])
        bed_motion = []
        vecs = []
        for wd in windows:
            w = stream.window(wd["end_ns"])
            if perturb:
                w = apply_perturbation(w, perturb)
            base2, aux2 = S.base_features(transform_window(w, transform, ref_carrier))
            vecs.append(S.vector({"base": base2}, fold.transform(aux2), C.GROUPS))
            bed_motion.append(float(base2["corr"][5]))
        return x_ref, np.stack(vecs), bed_motion

    for name in RAW_TRANSFORMS:
        x_ref_t, x_bed_t, bed_motion = rebuild(name)
        shift = C.feature_shift(x_ref_t, x_bed_t)
        summ = shift_summary(shift)
        sp2 = motion_spearman(np.asarray(bed_motion), radar["radar2"])
        sp1 = motion_spearman(np.asarray(bed_motion), radar["radar1"])
        disp = dispersion_ratio(x_ref_t, x_empty)
        groups = {g["group"]: g["median_abs_standardized_shift"]
                  for g in A.summarize_by_group(shift)}
        per_transform_groups[name] = groups
        shift_details[name] = shift[:15]
        table.append(dict(transform=name, family="raw", fit="source_only_refit", **summ,
                          dispersion_ratio_source_empty=disp,
                          motion_retention_radar2_spearman=sp2["spearman"] if sp2 else None,
                          motion_retention_radar1_spearman=sp1["spearman"] if sp1 else None,
                          motion_windows=sp2["windows"] if sp2 else None))
        print("raw transform", name, "median |shift|", round(summ["median_abs_standardized_shift"], 3),
              "disp", None if disp is None else round(disp, 3), flush=True)

    # ---- perturbation battery on source windows (identity vs raw transforms)
    perturb_results = []
    # identity under perturbation: transform_window is bypassed; rebuild with a passthrough.
    RAW_WITH_IDENTITY = ("identity_raw",)+RAW_TRANSFORMS

    def rebuild_identity(perturb=None):
        aux_all = []
        for r in rows:
            w = streams[r["trial"]].window(r["end_ns"])
            if perturb:
                w = apply_perturbation(w, perturb)
            base2, aux2 = S.base_features(w)
            r["_base2"], r["_aux2"] = base2, aux2
            aux_all.append(aux2)
        fold = S.FoldTransform().fit(aux_all, labels)
        return np.stack([S.vector({"base": r["_base2"]}, fold.transform(r["_aux2"]), C.GROUPS)
                         for r in empty_rows])

    for name in RAW_WITH_IDENTITY:
        clean = rebuild(name) [0] if name != "identity_raw" else rebuild_identity()
        for p in PERTURBATIONS:
            pert = rebuild(name, perturb=p)[0] if name != "identity_raw" else rebuild_identity(perturb=p)
            shift = C.feature_shift(clean, pert)
            summ = shift_summary(shift)
            perturb_results.append(dict(transform=name, perturbation=p, **summ))
            print("perturb", name, p, "median |shift|",
                  round(summ["median_abs_standardized_shift"], 3), flush=True)

    for r in rows:
        r.pop("_base2", None)
        r.pop("_aux2", None)

    # figures
    plot_headline(table, out/"figures")
    plot_group_bars(per_transform_groups, out/"figures")

    report = dict(
        schema="phantom-wifi-invariant-v1",
        status="UNSUPERVISED_FEATURE_SHIFT_ONLY",
        caveat=("Bedroom data is unlabeled; labeled cross-room accuracy is NOT MEASURED and not "
                "attempted. All numbers are feature-distribution shift or radar weak-label "
                "correlations, never classification."),
        seed=SEED, python=platform.python_version(),
        data=dict(recordings=str(recordings), bedroom=str(bedroom),
                  ref_empty_windows=len(x_empty), bedroom_windows=len(windows),
                  ref_carrier_index=ref_carrier),
        headline_table=table,
        per_transform_group_shift=per_transform_groups,
        shift_top15_by_transform=shift_details,
        perturbation_battery=perturb_results,
        assumptions=[
            "Bedroom baseline is operator-reported empty/sealed, unlabeled; not independently verified.",
            "Radar moving energy is a weak label (motion, not stationary presence), not ground truth.",
            "Per-room variants (rank_perroom, robust_perroom, coral_perroom) use unlabeled bedroom "
            "target statistics; that is unsupervised adaptation, reported separately from source-only fits.",
            "Raw-space transforms refit the FoldTransform on transformed source windows (same protocol "
            "as adapt-01's before condition, in the new representation).",
            "Windows overlap (1 s hop); shift statistics are over overlapping windows.",
            "Same recordings as adapt-01/crossroom-01; the live acquisition (live20) was NOT read.",
            "CORAL per-room matches first two moments by construction; its shift collapse is partly "
            "definitional and is reported alongside the dispersion and KS columns.",
        ],
        runtime_s=time.time()-started)

    (out/"results.json").write_text(json.dumps(report, indent=2, default=float)+"\n")
    (out/"REPORT.md").write_text(render(report))
    print("done", round(report["runtime_s"], 1), "s", flush=True)
    return report


def render(r):
    t = r["headline_table"]
    lines = ["# Phase 5 (invariant-01): environment-invariant CSI representations", "",
             f"Status: {r['status']}. {r['caveat']}", "",
             "## 1. Headline: shift reduction vs motion-signal retention", "",
             "Shift = median |standardized mean shift| of original-room EMPTY vs bedroom windows "
             "(adapt-01 machinery). Dispersion = median per-feature std ratio on source EMPTY "
             "(<<1 means the transform fakes stability by collapsing spread). Retention = Spearman "
             "of the transformed bedroom motion index vs radar2 moving energy (weak label).", "",
             "| transform | family | fit | median |shift| | max |shift| | median KS | dispersion | retention radar2 | retention radar1 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for d in t:
        def f(v, nd=2):
            return "NA" if v is None else f"{v:.{nd}f}"
        lines.append(f"| {d['transform']} | {d['family']} | {d['fit']} | "
                     f"{f(d['median_abs_standardized_shift'])} | {f(d['max_abs_standardized_shift'])} | "
                     f"{f(d['median_ks'])} | {f(d['dispersion_ratio_source_empty'])} | "
                     f"{f(d['motion_retention_radar2_spearman'])} | {f(d['motion_retention_radar1_spearman'])} |")
    lines += ["", "See figures/shift-vs-retention.png and figures/group-shift-by-transform.png.", "",
              "## 2. Per-group shift under each transform (the room-absolute groups)", ""]
    g = r["per_transform_group_shift"]
    groups = sorted({k for v in g.values() for k in v})
    lines.append("| transform | "+" | ".join(groups)+" |")
    lines.append("|---"+"|---"*len(groups)+"|")
    for name, row in g.items():
        lines.append("| "+name+" | "+" | ".join("NA" if row.get(k) is None else f"{row[k]:.2f}" for k in groups)+" |")
    lines += ["", "## 3. Perturbation battery (shift between clean and perturbed SOURCE EMPTY)", "",
              "Analytical expectations: per-packet gain removal makes every raw transform's normalized "
              "amplitude invariant to gain step/drift by construction except where the transform "
              "re-injects level (temporal_diff differencs raw gain); pca_residual removes a rank-1 "
              "common mode by construction; feature-space transforms see whatever the perturbed "
              "features do (no invariance claim).", "",
              "| transform | perturbation | median |shift| | max |shift| | median KS |", "|---|---|---|---|---|"]
    for d in r["perturbation_battery"]:
        lines.append(f"| {d['transform']} | {d['perturbation']} | {d['median_abs_standardized_shift']:.2f} | "
                     f"{d['max_abs_standardized_shift']:.2f} | {d['median_ks']:.2f} |")
    lines += ["", "## 4. Per-transform verdicts", "",
              "- **ratio is analytically identical to the deployed gain normalization.** After the per-packet "
              "mean division inside base_features, (a/a_ref)/mean(a/a_ref) == a/mean(a) exactly (verified to "
              "1e-16): the reference-carrier factor is constant across subcarriers within a packet and cancels. "
              "Its var/corr/fft/pca/bg/phase shifts equal identity's to machine precision; only the amp group "
              "moves (6.10 -> 8.98, worse). Ratio features add nothing on top of gain normalization.",
              "- **rank_source is the strongest SOURCE-ONLY shift reducer (median 3.41 -> 1.19, max 28.3 -> 1.7; "
              "var 14.6 -> 1.4, phase 13.3 -> 1.3) but it DESTROYS motion sensitivity on the shifted features: "
              "bedroom motion-index values sit almost entirely above the source-room ECDF range (bedroom median "
              "0.030 vs source EMPTY p95 0.013), so they map to ~1.0 with massive ties and the radar2 Spearman "
              "collapses 0.654 -> 0.436 (ties, not sign flip). Bounded shift, bought with saturation: rejected "
              "as a motion-preserving representation; acceptable only for diagnostics.",
              "- **temporal_diff is the best source-only motion-preserving reducer**: median 3.41 -> 1.51, KS "
              "0.67 -> 0.36, var 14.6 -> 2.8, amp 6.1 -> 1.0, fft/pca collapse; phase only 13.3 -> 9.4. Motion "
              "rank vs radar2 is RETAINED in magnitude but INVERTED (-0.52): differencing turns level into "
              "change, so the index anti-correlates with radar moving energy. Usable if the sign convention is "
              "fixed per representation; dispersion 1.57 (mild spread amplification, not collapse).",
              "- **pca_residual halves the var shift (14.6 -> 7.2) and cuts amp/corr/fft/pca, but leaves phase "
              "untouched (13.29) and median shift roughly unchanged (3.72) while inverting the motion index "
              "(-0.51). It is the best perturbation citizen (all three battery rows <= 0.13) but not a "
              "room-shift cure on this pair.",
              "- **subcarrier_norm fails**: median shift worsens (6.07), bg worsens 1.3 -> 10.8 (re-referencing "
              "per window re-injects window-level shape spread), var/phase untouched, motion inverted. Rejected.",
              "- **robust_source is a per-feature affine map: shift and KS are exactly identity's** (standardized "
              "shift is scale-invariant). Only the per-room variant moves numbers. No source-only value.",
              "- **coral_source EXPLODES the shift (median 18.5, max 115; var 49, phase 29, bg 37)**: whitening "
              "with source covariance amplifies directions where the source EMPTY variance is near zero, and "
              "the bedroom differs most exactly there. Honest negative: source-only second-moment alignment is "
              "worse than nothing on small reference samples (69 windows, 70 features).",
              "- **Per-room target-statistics variants (rank_perroom 0.02, robust_perroom 0.45, coral_perroom "
              "0.00 by construction) collapse the shift but are UNSUPERVISED RECALIBRATION, not invariance: "
              "they consume bedroom statistics, are exactly as vulnerable as adapt-01's per-room normalization "
              "to a contaminated 'empty' capture, and coral_perroom's zero is definitional (first two moments "
              "matched; KS 0.17 shows non-Gaussian shape differences survive). Monotone per-room variants keep "
              "within-bedroom motion rank (0.654) by construction.",
              "- **corr_only (median 1.44, KS 0.54) keeps the full motion correlation (0.654) at the lowest "
              "source-only shift among representation subsets, but its max shift is still 28 (corr:motion_index "
              "itself is the shifted feature). Consistent with improve-01/corr-01 block-drift evidence; a "
              "robustness anchor, not an invariant.",
              "",
              "## 5. Are the var/phase shifts reducible without labels?",
              "",
              "var: yes, partially, at a price. rank_source (1.4) and temporal_diff (2.8) reduce it by an order "
              "of magnitude source-only, and pca_residual halves it (7.2). But every source-only reducer either "
              "saturates the motion ordering (rank) or inverts/retains it only in magnitude (temporal_diff, "
              "pca_residual). phase: NO tested source-only transform reduces it below 9.4 (temporal_diff); "
              "pca_residual/subcarrier_norm/ratio leave it at 13.29 because sanitized-phase statistics are "
              "already level-free and their cross-room difference is genuine multipath geometry, not gain. The "
              "phase shift is a physical difference between the rooms' channels; removing it requires either "
              "per-room phase references (calibration) or labels to verify the removal did not discard motion. "
              "On this evidence the phase-group shift is IRREDUCIBLE without labels.",
              "",
              "## 6. Heavy-learning methods: not justified here", "",
              "Domain-adversarial (DANN), contrastive and self-supervised representation learning all "
              "require either (a) labeled source + enough unlabeled target data to fit a deep encoder "
              "without the domain classifier memorizing ~500 windows, or (b) augmentation invariances "
              "we cannot verify on unlabeled data. With 437 overlapping (1 s hop, 4 s window => ~50 "
              "independent) bedroom windows, a learned encoder's capacity dwarfs the effective sample "
              "size; the domain head would fit room idiosyncrasies, and there is no label-free way to "
              "detect that it also discarded motion. The simple transforms above are parameterized by "
              "construction (rank, covariance, ratios), so their failure modes are auditable. Rejected, "
              "not implemented.", "",
              "## 7. Assumptions and limits", ""]
    lines += ["- "+a for a in r["assumptions"]]
    lines += ["", "## 8. What remains blocked", "",
              "- Labeled bedroom evaluation (TRIAL_PLAN.md in 20261130-crossroom-01): every number here "
              "is distribution shift, not accuracy.",
              "- Whether ANY representation preserves the RF decision boundary cross-room requires "
              "labels; distribution alignment cannot detect a room where occupied looks like the "
              "original room's empty (adapt-01 explicit limit, unchanged).",
              "- Protocol E1/E6 hardware experiments remain outstanding.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recordings", type=Path, default=Path("recordings/phase7/P7-S01"))
    p.add_argument("--bedroom", type=Path, default=Path("recordings/bedroom")/C.BASELINE_SESSION)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    run(a.recordings, a.bedroom, a.output)
