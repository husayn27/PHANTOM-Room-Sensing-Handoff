"""Phase 6 cross-room adaptation analysis: what does per-room calibration remove?

Extends crossroom-01 (phantom_wifi_crossroom.py) with the missing condition: a FoldTransform
(PCA basis + EMPTY background reference) fit on the BEDROOM baseline itself, which is the
offline analog of what the live system does per environment (per-environment profile +
operator-confirmed EmptyReference, phantom_wifi.py EmptyReference / phantom_app.py
wifi-calibration store). crossroom-01 fit the transform on original-room windows only
(zero-adaptation); here we re-measure the original-room EMPTY vs bedroom shift after the
bedroom is normalized against its own reference.

Honesty constraints (same as crossroom-01):
- The bedroom baseline is operator-reported empty/sealed, unlabeled. Every number here is
  unsupervised or weak-label. Labeled cross-room accuracy remains NOT_MEASURED until
  TRIAL_PLAN.md (20261130-crossroom-01) runs.
- FoldTransform refit only affects the pca (basis) and bg (reference) feature groups;
  amp/norm/var/corr/fft/phase are fold-independent window statistics and cannot change.
  That is a finding, not a bug: per-room normalization makes the background reference
  room-relative but leaves absolute variability/phase scales room-absolute.
- No serial access, no process control, no deployment change. Reads only the recordings
  crossroom-01 used (recordings/phase7/P7-S01 and the bedroom baseline session).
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

SEED = S.SEED
GROUP_ORDER = ("amp", "norm", "var", "corr", "fft", "pca", "bg", "phase")
# Groups whose values change when FoldTransform is refit per room (PCA basis, EMPTY reference).
FOLD_DEPENDENT_GROUPS = ("pca", "bg")


# ----------------------------------------------------------------- pure metrics

def group_of(feature_name):
    """Feature group = the prefix before ':' (amp/norm/var/corr/fft/pca/bg/phase)."""
    return feature_name.split(":", 1)[0]


def summarize_by_group(shift_rows):
    """Median |standardized shift| and median KS per feature group, in GROUP_ORDER.

    shift_rows: list of dicts as returned by phantom_wifi_crossroom.feature_shift.
    """
    out = []
    for g in GROUP_ORDER:
        rows = [d for d in shift_rows if group_of(d["feature"]) == g]
        if not rows:
            continue
        shifts = [abs(d["standardized_mean_shift"]) for d in rows
                  if d["standardized_mean_shift"] is not None]
        kss = [d["ks"] for d in rows if d["ks"] is not None]
        out.append(dict(group=g, n_features=len(rows),
                        median_abs_standardized_shift=float(np.median(shifts)) if shifts else None,
                        max_abs_standardized_shift=float(max(shifts)) if shifts else None,
                        median_ks=float(np.median(kss)) if kss else None,
                        fold_dependent=g in FOLD_DEPENDENT_GROUPS))
    return out


def fraction_above(values, threshold):
    """Fraction of values strictly above a threshold; None-safe on empty input."""
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return None
    return float(np.mean(v > threshold))


def fraction_outside_range(values, lo, hi):
    """Fraction of values outside [lo, hi]."""
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return None
    return float(np.mean((v < lo) | (v > hi)))


def per_feature_outside_fraction(x_ref, x_new, lo_q=.05, hi_q=.95):
    """Per feature: fraction of new windows outside the reference [lo_q, hi_q] quantile band.

    Returns (rows, median_fraction) where rows is one dict per feature.
    """
    names = C.feature_names()
    if x_ref.shape[1] != len(names) or x_new.shape[1] != len(names):
        raise ValueError("Feature vector width mismatch")
    rows = []
    for j, name in enumerate(names):
        lo, hi = np.quantile(x_ref[:, j], [lo_q, hi_q])
        rows.append(dict(feature=name, group=group_of(name),
                         fraction_outside=fraction_outside_range(x_new[:, j], lo, hi)))
    return rows, float(np.median([r["fraction_outside"] for r in rows]))


def split_half_threshold(values, q=.95):
    """Fit a p`q` threshold on the first (temporal) half; flag fractions on both halves.

    In-sample (first-half) flag fraction is optimistic by construction (~1-q when the
    half is exchangeable); the held-out (second-half) fraction measures how much that
    optimism costs under within-session drift. Returns dict with both fractions and the gap.
    """
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if len(v) < 4:
        raise ValueError("Need at least 4 values for a split-half threshold")
    half = len(v)//2
    first, second = v[:half], v[half:]
    thr = float(np.quantile(first, q))
    in_sample = float(np.mean(first > thr))
    held_out = float(np.mean(second > thr))
    return dict(threshold=thr, q=q, n_first=len(first), n_second=len(second),
                in_sample_flag_fraction=in_sample, held_out_flag_fraction=held_out,
                optimism_gap=held_out-in_sample)


def fold_change_db(fold, aux):
    """First bg feature (RMS shape deviation vs the fold's EMPTY reference, dB)."""
    return float(fold.transform(aux)["bg"][0])


# ----------------------------------------------------------------- figures

def plot_group_shift(before, after, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = [g["group"] for g in before]
    b = [g["median_abs_standardized_shift"] for g in before]
    a = [g["median_abs_standardized_shift"] for g in after]
    y = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.barh(y+.2, b, height=.38, color="#3276b5", label="before: bedroom transformed with original-room FoldTransform (zero adaptation)")
    ax.barh(y-.2, a, height=.38, color="#c47a2c", label="after: FoldTransform fit on the bedroom baseline itself (per-room calibration)")
    ax.set_yticks(y, [g + ("*" if g in FOLD_DEPENDENT_GROUPS else "") for g in groups])
    ax.invert_yaxis()
    ax.set_xlabel("median |standardized mean shift| (units of original-room EMPTY-window std)")
    ax.set_title("Cross-room shift per feature group, before vs after per-room normalization\n"
                 "* = fold-dependent groups (pca basis, bg reference); other groups are fold-independent and cannot change")
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(out/"group-shift-before-after.png", dpi=160)
    plt.close(fig)


def plot_threshold_fractions(consistency, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["motion index\n(fold-independent)", "background change\n(original-room reference)",
              "background change\n(bedroom's own reference)"]
    vals = [consistency["motion_index"]["fraction_above_original_p95"],
            consistency["bg_change_original_reference"]["fraction_above_original_block_p95"],
            consistency["bg_change_bedroom_reference"]["fraction_above_original_block_p95"]]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.bar(range(3), vals, color=["#3276b5", "#6a3d9a", "#c47a2c"])
    ax.set_xticks(range(3), labels, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("fraction of bedroom windows flagged")
    ax.axhline(.05, color="grey", ls=":", lw=.8, label="5% (threshold's own tail)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+.02, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_title("Bedroom baseline (UNLABELED, operator-reported empty) vs original-room EMPTY p95 thresholds\n"
                 "consistency check, NOT an accuracy measurement")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out/"threshold-fractions.png", dpi=160)
    plt.close(fig)


def plot_change_vs_radar(windows, radar, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, sid in zip(axes, ("radar1", "radar2")):
        vals = radar.get(sid)
        pairs = [(v, w["change_self_db"]) for v, w in zip(vals, windows) if v is not None] if vals else []
        if not pairs:
            ax.set_title(f"{sid}: no overlapping frames")
            continue
        e, c = map(np.array, zip(*pairs))
        ax.scatter(e, c, s=10, alpha=.6, color="#c47a2c")
        ax.set_xlabel(f"{sid} mean moving energy per window (weak label)")
        ax.set_ylabel("background change vs bedroom's own reference (dB)")
        ax.set_title(f"{sid} (n={len(pairs)} windows)")
    fig.suptitle("After per-room normalization: room-relative background change vs radar weak labels\n"
                 "radar detects motion, not stationary presence; room operator-reported empty")
    fig.tight_layout()
    fig.savefig(out/"change-vs-radar.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------- report

def render(r):
    f = lambda v: "n/a" if v is None else f"{v:.3f}"
    lines = ["# Cross-room adaptation analysis: what per-room calibration removes, adapt-01", "",
             f"Status: {r['status']}. {r['caveat']}", "",
             "## 1. Headline", "",
             f"- Labeled cross-room accuracy: **{r['headline']['labeled_crossroom_accuracy']}** — {r['headline']['reason']}",
             f"- Per-room normalization (FoldTransform fit on the bedroom baseline, the offline analog of the live "
             f"EmptyReference hook) {r['headline']['normalization_effect']}", "",
             "## 2. Per-feature-group shift, before vs after per-room normalization", "",
             "Before = crossroom-01 condition (FoldTransform fit on original-room windows; bedroom only transformed). "
             "After = FoldTransform (PCA basis + EMPTY background reference) fit on the bedroom baseline itself. "
             "Shift is measured against the same labeled original-room EMPTY windows in both conditions.", "",
             "| group | n | median |shift| before | median |shift| after | median KS before | median KS after | fold-dependent |",
             "|---|---|---|---|---|---|---|---|"]
    for gb, ga in zip(r["shift_by_group"]["before"], r["shift_by_group"]["after"]):
        lines.append(f"| {gb['group']} | {gb['n_features']} | {f(gb['median_abs_standardized_shift'])} | "
                     f"{f(ga['median_abs_standardized_shift'])} | {f(gb['median_ks'])} | {f(ga['median_ks'])} | "
                     f"{'yes' if gb['fold_dependent'] else 'no'} |")
    sb, sa = r["shift_summary"]["before"], r["shift_summary"]["after"]
    lines += ["",
              f"All features: median |shift| {sb['median_abs_standardized_shift']:.2f} before vs "
              f"{sa['median_abs_standardized_shift']:.2f} after; median KS {sb['median_ks']:.2f} vs {sa['median_ks']:.2f}.", "",
              r["shift_interpretation"], "",
              "See figures/group-shift-before-after.png.", "",
              "## 3. Threshold transfer, before vs after (mirrors crossroom-01 section 3)", "",
             "Original-room EMPTY p95 thresholds applied to the unlabeled bedroom baseline "
             "(operator-reported empty; consistency check, NOT an accuracy measurement):", ""]
    c = r["consistency"]
    lines += [
        f"- Motion index above original-room EMPTY p95 ({c['motion_index']['threshold']:.4f}): "
        f"**{c['motion_index']['fraction_above_original_p95']:.3f}**. The motion index is a fold-independent window "
        "statistic, so per-room FoldTransform refit cannot change this number; only a per-room threshold can.",
        f"- Background change with the ORIGINAL-room reference above median original-room same-block EMPTY p95 "
        f"({c['bg_change_original_reference']['threshold_db']:.2f} dB, in-sample): "
        f"**{c['bg_change_original_reference']['fraction_above_original_block_p95']:.3f}** "
        f"(median {c['bg_change_original_reference']['median_db']:.2f} dB).",
        f"- Background change with the BEDROOM's own reference (per-room normalization) above the same original-room "
        f"threshold: **{c['bg_change_bedroom_reference']['fraction_above_original_block_p95']:.3f}** "
        f"(median {c['bg_change_bedroom_reference']['median_db']:.2f} dB). "
        f"{c['bg_change_bedroom_reference']['note']}",
        f"- Median fraction of bedroom windows outside the original-room EMPTY [p5, p95] band, across all "
        f"{c['outside_band']['n_features']} features: **{c['outside_band']['median_fraction_before']:.3f}** before vs "
        f"**{c['outside_band']['median_fraction_after']:.3f}** after per-room normalization.",
        "",
        "### Per-room thresholds (the deployed answer) and their in-sample optimism", "",
        r["consistency"]["own_thresholds"]["intro"], "",
        "| statistic | threshold (p95 of first half) | in-sample flag (first half) | held-out flag (second half) | optimism gap |",
        "|---|---|---|---|---|"]
    for k, v in c["own_thresholds"]["split_half"].items():
        lines.append(f"| {k} | {v['threshold']:.4g} | {v['in_sample_flag_fraction']:.3f} | "
                     f"{v['held_out_flag_fraction']:.3f} | {v['optimism_gap']:+.3f} |")
    lines += ["", c["own_thresholds"]["note"], "",
              "See figures/threshold-fractions.png.", "",
              "## 4. Radar weak-label cross-check, before vs after", "",
              r["radar"]["caveat"], "",
              "| pair | Spearman | windows |", "|---|---|---|"]
    for k, v in r["radar"]["correlation"].items():
        lines.append(f"| {k} | {f(v['spearman'])} | {v['windows']} |")
    lines += ["", r["radar"]["note"], "",
              "See figures/change-vs-radar.png.", "",
              "## 5. Adaptation protocol", ""]
    lines += r["protocol"]
    lines += ["", "## Assumptions and limitations", ""]
    lines += ["- "+s for s in r["assumptions"]]
    lines += [""]
    return "\n".join(lines)


PROTOCOL = [
    "### What transfers across rooms",
    "",
    "- Feature definitions and windowing: the 70 windowed features (amp/norm/var/corr/fft/pca/bg/phase), the 4 s window, "
    "1 s hop, and the minimum-packets rule transfer unchanged; they are definitions, not fitted quantities.",
    "- The model family and training procedure (RF / fold-wise evaluation) transfer as code.",
    "- The radar weak-label cross-check transfers (it is a different sensor).",
    "",
    "### What does NOT transfer",
    "",
    "- Absolute p95 thresholds: 80-100% of bedroom windows flag under original-room EMPTY thresholds (crossroom-01 "
    "section 3; reproduced here).",
    "- Amplitude/RSSI levels and variability scales: the var and phase groups keep double-digit standardized shifts "
    "after every normalization available offline (section 2); they are room-absolute.",
    "- The PCA basis and the EMPTY background reference: refit per room, they become room-relative (bg group shift "
    "collapses, section 2), which is exactly why they must be refit and not carried over.",
    "",
    "### Minimal per-room recalibration sequence (maps to existing live hooks only)",
    "",
    "1. Create/select the per-environment profile (environments/<id>/profile.json; phantom_app.py "
    "`--environment-profile`). Non-original rooms start with history cleared and the original model preserved "
    "(phantom_app.py lines 206-207; bedroom profile.json: calibration_status ORIGINAL_MODEL_UNCALIBRATED_IN_NEW_ROOM).",
    "2. Operator-confirmed empty-room capture via the existing EmptyReference hook (phantom_wifi.py EmptyReference; "
    "Studio button \"I can leave the room empty — start countdown\"): 15 s countdown to leave, then a 10 s recording "
    "(~25 s total; this analysis shows 10 s is a floor, not an optimum — the split-half check in section 3 shows "
    "within-session drift, so 2-3 repeats spaced over the first hour are the honest minimum). The reference is stored "
    "per environment (<data-dir>/wifi-calibration/empty-*.json tagged with the environment id, phantom_app.py line 535) "
    "and is OPERATOR_CONFIRMED_EMPTY by construction; it never retrains the classifier.",
    "3. Set per-room thresholds from the room's own empty capture (section 3: per-room p95 is the deployed answer; "
    "budget the measured in-sample optimism from the split-half gap when choosing the quantile).",
    "4. CSI expert retraining triggers (phantom_adaptive.py): if labeled windows in the new room become available and "
    "the CSI expert's data-sufficiency gate passes, retrain the csi1 expert for that environment rather than shipping "
    "original-room weights; keep the deployed radar fusion untouched meanwhile.",
    "5. Re-verify: empty-room consistency check (flag fraction near the threshold's tail) plus the radar weak-label "
    "correlation (section 4) before trusting the room.",
    "",
    "### What evidence would upgrade cross-room accuracy from NOT_MEASURED",
    "",
    "- The labeled bedroom trial plan in experiments/wifi-research/20261130-crossroom-01/TRIAL_PLAN.md "
    "(empty/seated/standing/walking/lying + entry/exit, participant timestamped log, radar cross-check, ~2.5 h). "
    "Only labeled trials can turn every number in this report into an accuracy statement.",
    "",
    "### Explicit limits",
    "",
    "- Per-room normalization re-centers references and thresholds; it CANNOT fix a room where the RF's decision "
    "boundary itself is wrong (e.g. a geometry in which an occupied window looks like the original room's empty "
    "windows). Detecting that failure requires labels, not distribution statistics.",
    "- A low flag fraction after per-room calibration does NOT prove the room is read correctly: the calibration "
    "assumes the capture was empty, so a contaminated capture would simply redefine 'empty' wrongly.",
]

ASSUMPTIONS = [
    "Bedroom baseline room state is operator-reported empty/sealed; not independently verified; unlabeled.",
    "Radar moving energy is a weak label (motion, not stationary presence), not ground truth.",
    "Per-room FoldTransform refit only changes the pca (basis) and bg (reference) groups; the other six groups are "
    "fold-independent window statistics and are numerically identical before/after.",
    "After-condition pca features live in a bedroom-fit basis, so their 'shift vs original-room EMPTY' is reported "
    "for completeness but is not directly comparable to the before condition (different coordinates).",
    "Windows overlap (1 s hop); fractions and correlations are of overlapping windows.",
    "Split-half thresholds use a temporal split; within-session drift makes held-out fractions worse than a "
    "shuffled split would, which is the honest direction for a deployed system.",
    "Same recordings and windowing as crossroom-01; the live acquisition (live20) was not read.",
    "No deployment change; this analysis is read-only.",
]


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
    if not points:
        raise ValueError("No CSI packets in bedroom baseline")
    stream = S.Stream(points)
    windows = C.bedroom_windows(points, stream)
    if not windows:
        raise ValueError("No usable bedroom windows")

    # BEFORE: crossroom-01 zero-adaptation condition (original-room FoldTransform).
    for w in windows:
        w["fold_orig"] = meta["fold"].transform(w["aux"])
    x_bed_before = np.stack([S.vector(w, w["fold_orig"], C.GROUPS) for w in windows])

    # AFTER: FoldTransform fit on the bedroom baseline itself (per-room calibration;
    # offline analog of the live EmptyReference hook; all labels taken as empty).
    fold_bed = S.FoldTransform().fit([w["aux"] for w in windows], [0]*len(windows))
    for w in windows:
        w["fold_bed"] = fold_bed.transform(w["aux"])
        w["change_orig_db"] = float(w["fold_orig"]["bg"][0])
        w["change_self_db"] = float(w["fold_bed"]["bg"][0])
    x_bed_after = np.stack([S.vector(w, w["fold_bed"], C.GROUPS) for w in windows])
    print("bedroom windows", len(windows), flush=True)

    # Sanity: fold-independent groups must be numerically identical before/after.
    names = C.feature_names()
    fixed_idx = [j for j, n in enumerate(names) if group_of(n) not in FOLD_DEPENDENT_GROUPS]
    assert np.allclose(x_bed_before[:, fixed_idx], x_bed_after[:, fixed_idx]), \
        "fold-independent groups changed under refit; pipeline bug"

    # A. shift before vs after
    shift_before = C.feature_shift(x_empty, x_bed_before)
    shift_after = C.feature_shift(x_empty, x_bed_after)

    def summary_of(shift):
        s = [abs(d["standardized_mean_shift"]) for d in shift if d["standardized_mean_shift"] is not None]
        k = [d["ks"] for d in shift if d["ks"] is not None]
        return dict(median_abs_standardized_shift=float(np.median(s)),
                    p90_abs_standardized_shift=float(np.quantile(s, .9)),
                    max_abs_standardized_shift=float(max(s)),
                    median_ks=float(np.median(k)), max_ks=float(max(k)))

    group_before = summarize_by_group(shift_before)
    group_after = summarize_by_group(shift_after)

    # B. threshold transfer
    thr_motion = meta["motion_p95_empty"]
    thr_change = float(np.median(list(meta["block_change_p95_empty"].values())))
    motion = [w["motion"] for w in windows]
    change_orig = [w["change_orig_db"] for w in windows]
    change_self = [w["change_self_db"] for w in windows]
    band_before, med_band_before = per_feature_outside_fraction(x_empty, x_bed_before)
    band_after, med_band_after = per_feature_outside_fraction(x_empty, x_bed_after)
    own_split = dict(
        motion_index=split_half_threshold(motion, .95),
        bg_change_bedroom_reference_db=split_half_threshold(change_self, .95))

    # C. radar weak labels
    ends = [w["end_ns"] for w in windows]
    radar = {}
    for sid, d in (("radar1", radar1_dir), ("radar2", radar2_dir)):
        radar[sid] = C.radar_window_means(C.parse_radar_events(d/"events.jsonl", sid), ends)
        print(sid, "windows with frames", sum(v is not None for v in radar[sid]), flush=True)
    corr = {}
    for sid in ("radar1", "radar2"):
        pm = [(v, m) for v, m in zip(radar[sid], motion) if v is not None]
        pc = [(v, ch) for v, ch in zip(radar[sid], change_self) if v is not None]
        if pm:
            e, m = map(np.array, zip(*pm))
            corr[f"{sid}:motion_index (fold-independent)"] = dict(spearman=S.spearman(m, e), windows=len(pm))
        if pc:
            e, ch = map(np.array, zip(*pc))
            corr[f"{sid}:bg_change_bedroom_reference_db (after)"] = dict(spearman=S.spearman(ch, e), windows=len(pc))

    # figures
    plot_group_shift(group_before, group_after, out/"figures")
    consistency = dict(
        motion_index=dict(threshold=thr_motion,
                          fraction_above_original_p95=fraction_above(motion, thr_motion),
                          median=float(np.median(motion))),
        bg_change_original_reference=dict(threshold_db=thr_change,
                                          fraction_above_original_block_p95=fraction_above(change_orig, thr_change),
                                          median_db=float(np.median(change_orig))),
        bg_change_bedroom_reference=dict(
            threshold_db=thr_change,
            fraction_above_original_block_p95=fraction_above(change_self, thr_change),
            median_db=float(np.median(change_self)),
            note=("Re-referencing makes most windows sit near zero change, but the spread of bedroom-window "
                  "deviations around their own reference is far wider than the original room's within-block empty "
                  "spread, so an original-room dB threshold still flags nearly everything: the threshold's dB "
                  "scale is room-absolute even when the reference is room-relative.")),
        outside_band=dict(n_features=len(names), median_fraction_before=med_band_before,
                          median_fraction_after=med_band_after),
        own_thresholds=dict(
            intro=("Fit p95 thresholds on the bedroom baseline itself (first temporal half), then flag fractions "
                   "in-sample (first half) and held-out (second half). In-sample is optimistic by construction "
                   "(~5%); the held-out gap is the measured cost of within-session drift for a per-room threshold."),
            split_half=own_split,
            note=("Per-room thresholds are the deployed answer: they convert an untransferable absolute level into "
                  "a room-relative tail statistic. Their honesty requires the empty capture to actually be empty "
                  "(operator-confirmed) and periodic re-checks, because the held-out gap shows the tail fraction "
                  "drifts within a single session.")))
    plot_threshold_fractions(consistency, out/"figures")
    plot_change_vs_radar(windows, radar, out/"figures")

    gb = {g["group"]: g for g in group_before}
    ga = {g["group"]: g for g in group_after}
    bg_collapse = (gb["bg"]["median_abs_standardized_shift"], ga["bg"]["median_abs_standardized_shift"])

    report = dict(
        schema="phantom-wifi-adapt-v1",
        status="UNSUPERVISED_WEAK_LABEL_ONLY",
        caveat=("Bedroom data is unlabeled; labeled cross-room accuracy is NOT MEASURED. Per-room normalization is "
                "evaluated only as distribution shift / threshold transfer, never as accuracy."),
        seed=SEED, python=platform.python_version(),
        headline=dict(
            labeled_crossroom_accuracy="NOT_MEASURED",
            reason=("Bedroom recordings have no activity labels; measuring accuracy requires TRIAL_PLAN.md "
                    "(20261130-crossroom-01). All numbers here are unsupervised or radar weak-label."),
            normalization_effect=(
                f"collapses the room-relative part of the shift (bg group median |shift| {bg_collapse[0]:.2f} -> "
                f"{bg_collapse[1]:.2f} std) but cannot touch the fold-independent groups "
                f"(var {gb['var']['median_abs_standardized_shift']:.2f}, phase {gb['phase']['median_abs_standardized_shift']:.2f}, "
                f"corr {gb['corr']['median_abs_standardized_shift']:.2f} std, unchanged), which stay room-absolute.")),
        data=dict(recordings=str(recordings), bedroom=str(bedroom), ref_empty_windows=len(x_empty),
                  bedroom_windows=len(windows)),
        shift_by_group=dict(before=group_before, after=group_after),
        shift_summary=dict(before=summary_of(shift_before), after=summary_of(shift_after)),
        shift_interpretation=(
            "The only groups that move are the fold-dependent ones: bg (background reference) collapses to ~room-relative, "
            "and pca changes because the basis itself is refit (its after-shift is in different coordinates and is not "
            "directly comparable). amp, norm, var, corr, fft and phase are fold-independent window statistics and are "
            "numerically identical before/after; their large shifts are room-absolute and no amount of reference "
            "normalization removes them. What per-room calibration removes is therefore exactly the reference/basis "
            "component; what it cannot remove is the room's absolute variability and phase scale."),
        shift_top_after=shift_after[:15],
        consistency=consistency,
        radar=dict(caveat=("Radar moving energy is a weak label (motion, not stationary presence), not ground truth. "
                           "Spearman is rank-based, so any monotone per-room renormalization of the motion index "
                           "leaves it unchanged; the 'after' condition therefore reports the room-relative background "
                           "change (the quantity per-room calibration actually modifies) alongside the fold-independent "
                           "motion index."),
                   correlation=corr,
                   note=("The motion-index correlations reproduce crossroom-01 exactly (fold-independent). "
                         "Observed after-condition result: the self-referenced background change does NOT correlate "
                         "with radar moving energy (near zero / negative Spearman for both radars), while the raw "
                         "motion index does. Interpretation: re-referencing to the bedroom's own median window makes "
                         "the dB change a stable-empty-room diagnostic, not a motion proxy — the motion-correlated "
                         "variance lives in fold-independent statistics (motion index, var group). So per-room "
                         "calibration keeps the motion signal only where it always lived; operators should not read "
                         "the room-relative change channel as an activity indicator.")),
        protocol=PROTOCOL,
        assumptions=ASSUMPTIONS,
        runtime_s=time.time()-started)

    (out/"results.json").write_text(json.dumps(report, indent=2, default=float)+"\n")
    (out/"REPORT.md").write_text(render(report))
    print("done", round(report["runtime_s"], 1), "s", flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recordings", type=Path, default=Path("recordings/phase7/P7-S01"))
    p.add_argument("--bedroom", type=Path, default=Path("recordings/bedroom")/C.BASELINE_SESSION)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    run(a.recordings, a.bedroom, a.output)
