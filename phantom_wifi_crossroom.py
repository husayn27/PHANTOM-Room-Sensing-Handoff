"""Cross-room generalization analysis: original room (labeled) -> bedroom (unlabeled).

Read-only analysis. The bedroom baseline has no activity labels, so cross-room labeled
accuracy is NOT MEASURED here; only unsupervised / weak-label analyses are reported.
Bedroom baseline is operator-reported empty/sealed; that is an assumption, not a label.

Reuses the run-03 feature pipeline (phantom_wifi_study): same 4 s windows, same feature
groups (MAIN_GROUPS), same FoldTransform semantics (PCA basis + EMPTY background reference
fit on original-room windows only). Bedroom CSI is the deployed 5 Hz text format, so the
window length in seconds is unchanged and each window simply holds ~20 packets.

Hard rule: no serial access, no process control, no deployment change.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import argparse
import csv
import json
from pathlib import Path
import platform
import time

import numpy as np

import phantom_wifi_study as S

SEED = S.SEED
WINDOW_NS = S.WINDOW_NS
HOP_NS = S.HOP_NS
FS = S.FS
GROUPS = S.MAIN_GROUPS
# A 4 s window at the deployed 5 Hz text CSI rate holds ~20 packets; require at least 70%
# so FFT/correlation features are computed on comparable support.
MIN_PACKETS = 14
# Minimum coverage: first packet must fall in the first second of the window.
MAX_LEAD_NS = 1_000_000_000
BASELINE_SESSION = "acquisition-20261130T023015Z-baseline"


# ----------------------------------------------------------------- feature names

def feature_names():
    """Human-readable names for the MAIN_GROUPS feature vector (order matches S.vector)."""
    names = []
    names += ["amp:gain_temporal_cv", "amp:cv_mean", "amp:cv_max", "amp:cv_median",
              "amp:rssi_std", "amp:rssi_absdiff_mean"]
    names += [f"norm:shape_band_{i+1}" for i in range(8)]
    names += [f"var:sd_band_{i+1}" for i in range(8)]+["var:sd_mean", "var:sd_max", "var:mean_abs_packet_diff"]
    names += ["corr:mean", "corr:abs_mean", "corr:adjacent_mean", "corr:frac_abs_gt_0.5",
              "corr:top_eig_share", "corr:motion_index", "corr:lag1_autocorr"]
    bands = ["0.25-0.5Hz", "0.5-1Hz", "1-1.5Hz", "1.5-2.5Hz"]
    names += [f"fft:log_power_{b}" for b in bands]+[f"fft:power_fraction_{b}" for b in bands]
    names += ["pca:log_var_pc1", "pca:log_var_pc2", "pca:log_var_pc3", "pca:window_var_share",
              "pca:energy_frac_pc1", "pca:energy_frac_pc2", "pca:energy_frac_pc3"]
    names += ["bg:rms_shape_dev_db", "bg:max_shape_dev_db"]+[f"bg:abs_dev_band_{i+1}" for i in range(8)]+ \
             ["bg:mean_log_sd_ratio", "bg:max_log_sd_ratio"]
    names += [f"phase:circular_std_band_{i+1}" for i in range(8)]+["phase:circular_std_mean",
                                                                   "phase:circular_std_median", "phase:mean_abs_packet_phase_diff"]
    assert len(names) == 70
    return names


# ----------------------------------------------------------------- original room

def load_original_empty(recordings):
    """Labeled original-room study windows (run-02/run-03 data path).

    Returns (X_empty, meta) where X_empty is the MAIN_GROUPS vector for every valid 1 s-hop
    static EMPTY window, transformed with a FoldTransform fit on all original-room training
    windows (mirroring run-03's full_fold). The fold transform, the raw base rows and the
    p95 motion-index threshold over EMPTY windows are exposed for downstream analyses.
    """
    import phantom_five_prelim as P7
    import phantom_wifi_benchmark as B
    trials, excluded = P7.catalog(recordings)
    streams = {t["recording_id"]: S.Stream(t["points"]["csi1"]) for t in trials}
    rows = B.dataset(trials)
    for r in rows:
        r["base"], r["aux"] = S.base_features(streams[r["trial"]].window(r["end_ns"]))
        r["motion"] = float(r["base"]["corr"][5])
    y_all = np.array([r["label"] for r in rows])
    fold = S.FoldTransform().fit([r["aux"] for r in rows], y_all)
    for r in rows:
        r["fold_all"] = fold.transform(r["aux"])
    empty = [r for r in rows if r["label"] == 0]
    x_empty = np.stack([S.vector(r, r["fold_all"], GROUPS) for r in empty])
    # Same-block EMPTY change thresholds (mirrors run-03 capabilities; in-sample, optimistic).
    block_change = {}
    for b in sorted({r["block"] for r in rows}):
        bf = S.FoldTransform().fit([r["aux"] for r in rows if r["block"] == b],
                                   [r["label"] for r in rows if r["block"] == b])
        block_change[f"B{b:02d}"] = float(np.quantile(
            [bf.transform(r["aux"])["bg"][0] for r in empty if r["block"] == b], .95))
    meta = dict(fold=fold, rows=rows, empty=empty, streams=streams, excluded=excluded,
                trials=len(trials), windows_total=len(rows), empty_windows=len(empty),
                empty_trials=sorted({r["trial"] for r in empty}),
                motion_p95_empty=float(np.quantile([r["motion"] for r in empty], .95)),
                block_change_p95_empty=block_change)
    return x_empty, meta


# ----------------------------------------------------------------- bedroom data

def parse_bedroom_csi(events_path):
    """Stream a radar2 events.jsonl and decode csi_packet rows (deployed 5 Hz text format).

    Returns points compatible with phantom_wifi_study.Stream: host_ns, values(spectrum/rssi)
    and complex I/Q from the raw row. Never holds the file in memory.
    """
    import phantom_wifi_raw as R
    from csi_packet import decode
    from phantom_hardware import CSI_HEADER
    points = []
    with open(events_path) as f:
        for line in f:
            e = json.loads(line)
            if e["kind"] != "csi_packet":
                continue
            p = e["payload"]
            fields = next(csv.reader([bytes.fromhex(p["raw_hex"]).decode().strip()]))
            if len(fields) != len(CSI_HEADER):
                raise ValueError("Bedroom CSI column mismatch")
            row = dict(zip(CSI_HEADER, fields))
            point = decode(row)
            points.append(dict(host_ns=p["host_ns"], epoch=p.get("epoch", 0), sequence=point["id"],
                               iq=R.complex_csi(row),
                               values=dict(spectrum=point["spectrum"], rssi=point["rssi"],
                                           channel=point["channel"])))
    points.sort(key=lambda p: p["host_ns"])
    return points


def parse_radar_events(events_path, sensor):
    """Stream radar packet events for one sensor; returns (host_ns, moving_energy, stationary_energy, state)."""
    out = []
    with open(events_path) as f:
        for line in f:
            e = json.loads(line)
            if e["kind"] != "packet" or e["payload"].get("sensor") != sensor:
                continue
            p = e["payload"]
            v = p.get("values") or {}
            if "moving_energy" not in v:
                continue
            out.append(dict(host_ns=p["host_ns"], moving_energy=float(v["moving_energy"]),
                            stationary_energy=float(v.get("stationary_energy", np.nan)),
                            reported_state=v.get("reported_state")))
    out.sort(key=lambda p: p["host_ns"])
    return out


def bedroom_windows(points, stream, ends=None):
    """Every usable window of the bedroom baseline at 1 s hop (unlabeled)."""
    if ends is None:
        ends = range(int(stream.host[0])+WINDOW_NS, int(stream.host[-1])+1, HOP_NS)
    out = []
    for end in ends:
        w = stream.window(end)
        n = len(w["amp"])
        # Require packet count and span coverage: first packet inside the first second of the
        # window and the last packet inside the final second.
        if n < MIN_PACKETS or w["t"][0] > -WINDOW_NS/1e9+MAX_LEAD_NS/1e9 or w["t"][-1] < -MAX_LEAD_NS/1e9:
            continue
        base, aux = S.base_features(w)
        out.append(dict(end_ns=end, packets=n, base=base, aux=aux, motion=float(base["corr"][5]),
                        doppler_log=S.doppler_log(base),
                        gain_cv=float(base["amp"][0]), log10_mean_amplitude=float(base["levels"][0]),
                        rssi_mean=float(base["levels"][1]),
                        phase_circular_std_mean=float(base["phase"][8])))
    return out


def radar_window_means(events, ends, span_ns=WINDOW_NS):
    """Mean moving energy per window end; None when no radar frame falls inside."""
    host = np.array([e["host_ns"] for e in events], dtype=np.int64)
    energy = np.array([e["moving_energy"] for e in events])
    out = []
    for end in ends:
        lo, hi = np.searchsorted(host, end-span_ns, "right"), np.searchsorted(host, end, "right")
        out.append(float(energy[lo:hi].mean()) if hi > lo else None)
    return out


# ----------------------------------------------------------------- shift metrics

def ks_statistic(a, b):
    from scipy.stats import ks_2samp
    if len(a) < 2 or len(b) < 2:
        return None
    return float(ks_2samp(a, b).statistic)


def standardized_shift(a, b):
    """(mean(b)-mean(a))/std(a); None if the reference std is degenerate."""
    s = float(np.std(a))
    if s < 1e-12:
        return None
    return float((np.mean(b)-np.mean(a))/s)


def feature_shift(x_ref, x_new):
    names = feature_names()
    if x_ref.shape[1] != len(names) or x_new.shape[1] != len(names):
        raise ValueError("Feature vector width mismatch")
    out = []
    for j, name in enumerate(names):
        out.append(dict(feature=name, ks=ks_statistic(x_ref[:, j], x_new[:, j]),
                        standardized_mean_shift=standardized_shift(x_ref[:, j], x_new[:, j]),
                        ref_median=float(np.median(x_ref[:, j])), new_median=float(np.median(x_new[:, j])),
                        ref_std=float(np.std(x_ref[:, j]))))
    out.sort(key=lambda d: -(abs(d["standardized_mean_shift"]) if d["standardized_mean_shift"] is not None else -1))
    return out


# ----------------------------------------------------------------- figures

def plot_pca_shift(x_ref, x_new, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    mu, sd = x_ref.mean(0), np.maximum(x_ref.std(0), 1e-12)
    pca = PCA(2, random_state=SEED).fit((x_ref-mu)/sd)
    a, b = pca.transform((x_ref-mu)/sd), pca.transform((x_new-mu)/sd)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(a[:, 0], a[:, 1], s=18, alpha=.6, color="#3276b5",
               label=f"original room EMPTY windows (n={len(a)}, labeled)")
    ax.scatter(b[:, 0], b[:, 1], s=18, alpha=.6, color="#c47a2c",
               label=f"bedroom baseline windows (n={len(b)}, UNLABELED; operator-reported empty)")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    ax.set_title("Cross-room feature shift · PCA fit on original-room EMPTY windows\n"
                 "unsupervised; bedroom labels not measured")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out/"pca-shift.png", dpi=160)
    plt.close(fig)
    return dict(explained_variance_ratio=[float(v) for v in pca.explained_variance_ratio_])


def plot_feature_shift(shift, out, top=15):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sel = shift[:top]
    fig, ax = plt.subplots(figsize=(9, .42*len(sel)+1.5))
    vals = [abs(d["standardized_mean_shift"]) if d["standardized_mean_shift"] is not None else 0. for d in sel]
    ax.barh(range(len(sel)), vals, color="#3276b5")
    ax.set_yticks(range(len(sel)), [d["feature"] for d in sel], fontsize=7)
    ax.invert_yaxis()
    for i, d in enumerate(sel):
        ks = "n/a" if d["ks"] is None else f"{d['ks']:.2f}"
        ax.text(vals[i], i, f"  |shift|={vals[i]:.2f} std, KS={ks}", va="center", fontsize=6)
    ax.set_xlabel("|standardized mean shift| (units of original-room EMPTY-window std)")
    ax.set_title(f"Top {len(sel)} shifted features · original EMPTY vs bedroom baseline\n"
                 "unlabeled/unsupervised; bedroom baseline assumed empty (operator-reported)")
    ax.set_xlim(0, max(vals+[1e-9])*1.45)
    fig.tight_layout()
    fig.savefig(out/"feature-shift.png", dpi=160)
    plt.close(fig)


def plot_bedroom_timeline(windows, radar, thr_motion, change_thr, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t0 = windows[0]["end_ns"]
    t = [(w["end_ns"]-t0)/1e9 for w in windows]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    ax = axes[0]
    ax.plot(t, [w["motion"] for w in windows], lw=.9, color="#3276b5", label="CSI motion index")
    ax.axhline(thr_motion, color="red", ls="--", lw=.8,
               label=f"original-room EMPTY p95 ({thr_motion:.4f})")
    ax.set_ylabel("CSI motion index")
    ax.set_title("Bedroom baseline (UNLABELED, operator-reported empty) · consistency check, NOT an accuracy measurement")
    ax.legend(fontsize=8, loc="upper right")
    ax = axes[1]
    ax.plot(t, [w["change_self_db"] for w in windows], lw=.9, color="#6a3d9a",
            label="background change vs bedroom's own median window (unsupervised)")
    ax.axhline(change_thr, color="red", ls="--", lw=.8,
               label=f"median original-room same-block EMPTY p95 ({change_thr:.2f} dB, in-sample)")
    ax.set_ylabel("background change (dB)")
    ax.set_xlabel("seconds after first bedroom window end")
    ax.legend(fontsize=8, loc="upper right")
    ax2 = axes[0].twinx()
    for sid, color in (("radar1", "#c47a2c"), ("radar2", "#2c8c57")):
        vals = radar.get(sid)
        if vals:
            ax2.plot(t, [np.nan if v is None else v for v in vals], lw=.7, alpha=.8, color=color,
                     label=f"{sid} moving energy (weak ref)")
    ax2.set_ylabel("radar moving energy", fontsize=8)
    ax2.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out/"bedroom-timeline.png", dpi=150)
    plt.close(fig)


def plot_motion_vs_radar(windows, radar, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, sid in zip(axes, ("radar1", "radar2")):
        vals = radar.get(sid)
        if not vals:
            ax.set_title(f"{sid}: no frames")
            continue
        pairs = [(v, w["motion"]) for v, w in zip(vals, windows) if v is not None]
        if not pairs:
            ax.set_title(f"{sid}: no overlapping frames")
            continue
        e, m = map(np.array, zip(*pairs))
        ax.scatter(e, m, s=10, alpha=.6, color="#3276b5")
        ax.set_xlabel(f"{sid} mean moving energy per window (weak label)")
        ax.set_ylabel("CSI motion index")
        ax.set_yscale("log")
        ax.set_title(f"{sid} (n={len(pairs)} windows)")
    fig.suptitle("Bedroom baseline · CSI motion index vs radar moving energy\n"
                 "radar is a weak label (motion, not stationary presence); room operator-reported empty")
    fig.tight_layout()
    fig.savefig(out/"motion-vs-radar.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------- report

def render(r):
    f = lambda v: "n/a" if v is None else f"{v:.3f}"
    lines = ["# Cross-room generalization analysis: original room -> bedroom, crossroom-01", "",
             f"Status: {r['status']}. {r['caveat']}", "",
             "## 1. Headline: labeled cross-room accuracy", "",
             f"**{r['headline']['labeled_crossroom_accuracy']}** — {r['headline']['reason']}", "",
             "What is needed to measure it: the minimal labeled bedroom trial plan in section 5 "
             "(see also TRIAL_PLAN.md). Until those labels exist, every number below is unsupervised "
             "or weak-label only.", "",
             "## 2. CSI feature distribution shift (original-room EMPTY vs bedroom baseline)", "",
             f"- Same windowed features as run-03 ({', '.join(GROUPS)}; {r['shift']['n_features']} features); "
             f"{r['shift']['ref_windows']} original-room EMPTY windows (1 s hop, overlapping) vs "
             f"{r['shift']['bedroom_windows']} bedroom windows (1 s hop).",
             f"- Bedroom CSI rate: {r['bedroom']['csi_rate_hz']:.2f} Hz text (deployed firmware); window length kept at "
             f"{WINDOW_NS//1_000_000_000} s in seconds, so each bedroom window holds ~{r['bedroom']['median_packets_per_window']:.0f} "
             f"packets (minimum accepted {MIN_PACKETS}). No other parameter adaptation.",
             "- FoldTransform (PCA basis + background reference) fit on original-room windows only; bedroom windows are "
             "only transformed. Unlabeled/unsupervised; bedroom baseline assumed empty (operator-reported).", "",
             "Top shifted features (|standardized mean shift| in units of original-room EMPTY-window std; KS = two-sample "
             "Kolmogorov-Smirnov statistic):", "",
             "| feature | KS | standardized shift | original median | bedroom median |", "|---|---|---|---|---|"]
    for d in r["shift"]["top"]:
        lines.append(f"| {d['feature']} | {f(d['ks'])} | {'n/a' if d['standardized_mean_shift'] is None else f'{d['standardized_mean_shift']:+.2f}'} | "
                     f"{d['ref_median']:.4g} | {d['new_median']:.4g} |")
    s = r["shift"]["summary"]
    lines += ["",
              f"Summary: median |standardized shift| {s['median_abs_standardized_shift']:.2f}, "
              f"p90 {s['p90_abs_standardized_shift']:.2f}, max {s['max_abs_standardized_shift']:.2f}; "
              f"median KS {s['median_ks']:.2f}, max KS {s['max_ks']:.2f}. "
              "Interpretation: large shifts are expected (new room, new placement, absolute amplitude/RSSI levels "
              "differ); this quantifies how far the bedroom is from the training distribution, not whether the "
              "deployed model still works there.", "",
              f"PCA (fit on original-room EMPTY windows): PC1+PC2 explain {100*sum(r['shift']['pca']['explained_variance_ratio']):.1f}% "
              "of original-room variance; see figures/pca-shift.png and figures/feature-shift.png.", "",
              "## 3. Empty-room consistency check (bedroom baseline)", "",
              f"{r['consistency']['basis']}", "",
              f"- Windows analyzed: {r['consistency']['windows']} (1 s hop, overlapping).",
              f"- Motion index above original-room EMPTY p95 ({r['consistency']['motion_threshold']:.4f}): "
              f"**{r['consistency']['fraction_motion_above_empty_p95']:.3f}** of windows.",
              f"- Background change (vs bedroom's own median window, unsupervised) above median original-room "
              f"same-block EMPTY p95 ({r['consistency']['change_threshold_db']:.2f} dB, in-sample): "
              f"**{r['consistency']['fraction_change_above_block_p95']:.3f}** of windows.",
              f"- Median bedroom motion index {r['consistency']['median_motion_index']:.4f}; median bedroom background "
              f"change {r['consistency']['median_change_db']:.2f} dB.", "",
              "The baseline was operator-reported empty/sealed, so a well-behaved proxy should flag a low fraction. "
              "This is a consistency check, NOT an accuracy measurement: a high fraction would not prove error "
              "(the room could have been disturbed, or the threshold may not transfer), and a low fraction would "
              "not prove accuracy (no labels).", "",
              "**Observed:** the flagged fractions are high, i.e. original-room EMPTY thresholds do NOT transfer to "
              "the bedroom. This is consistent with the large distribution shift measured in section 2 (the thresholds "
              "are within-session statistics; the change threshold is additionally in-sample and optimistic). It is "
              "NOT evidence that the bedroom was occupied: the radar weak reference (section 4) reports zero moving "
              "energy for most windows.", "",
              f"Post-hoc time split ({r['consistency']['segments']['note']}): "
              f"first 90 s fraction {r['consistency']['segments']['first_90s']['fraction_motion_above_empty_p95']:.3f} "
              f"(median motion {r['consistency']['segments']['first_90s']['median_motion_index']:.4f}); after 90 s fraction "
              f"{r['consistency']['segments']['after_90s']['fraction_motion_above_empty_p95']:.3f} "
              f"(median motion {r['consistency']['segments']['after_90s']['median_motion_index']:.4f}).", "",
              "## 4. CSI motion index vs radar weak labels (bedroom)", "",
             f"{r['radar']['caveat']}", "",
              "| pair | Spearman | windows |", "|---|---|---|"]
    for k, v in r["radar"]["correlation"].items():
        lines.append(f"| {k} | {f(v['spearman'])} | {v['windows']} |")
    es = r["radar"].get("energy_summary", {})
    if es:
        lines += ["", "Radar weak-label levels (window-mean moving energy): "+" ; ".join(
            f"{sid} median {v['median_window_mean_moving_energy']:.1f}, "
            f"{v['fraction_windows_energy_above_0']:.3f} of windows above 0" for sid, v in es.items())+
            ". Nonzero episodes in an operator-reported empty room are expected from this sensor "
            "(sensitivity through walls, false triggers) and are one more reason radar is a weak label."]
    lines += ["", "See figures/motion-vs-radar.png and figures/bedroom-timeline.png.", "",
              "## 5. Minimal labeled bedroom trial plan", "",
              "Written standalone to TRIAL_PLAN.md in this directory. Summary:", ""]
    lines += ["- "+s for s in r["trial_plan_summary"]]
    lines += ["", "## Assumptions and limitations", ""]
    lines += ["- "+s for s in r["assumptions"]]
    lines += [""]
    return "\n".join(lines)


TRIAL_PLAN = """# Minimal labeled bedroom trial plan (cross-room evaluation)

Goal: measure labeled cross-room accuracy of the deployed RF (original-room training) in the
bedroom, and collect enough labels to evaluate simple adaptation. Everything below is the
minimal protocol; nothing here has been run yet.

## Fixed setup

- Same two-node hardware as the baseline acquisition (TX radar1 + RX radar2, fixed placement).
- Record node placement (photo + distances) so it can be reproduced between repeats.
- CSI rate: adopted rate per Phase 2 decision (do not assume 5 Hz or 20 Hz; record whatever
  Phase 2 adopts, and keep it constant within the bedroom cohort).
- One participant, one room, one visit (matches the original-room cohort's granularity).

## Trials (labels from a participant-kept timestamped log; radar weak labels as cross-check)

| # | activity | duration | repeats | label |
|---|---|---|---|---|
| 1 | empty room, door closed | 10 min | 2 (one at start, one at end) | EMPTY |
| 2 | seated still in bed-side chair | 5 min | 2 | STATIONARY |
| 3 | standing still at fixed mark | 5 min | 2 | STATIONARY |
| 4 | slow walking on a fixed taped path | 5 min | 2 | WALKING |
| 5 | lying in bed, still | 10 min | 2 | STATIONARY (new posture; report separately as LYING) |
| 6 | entry/exit transitions (enter, stand 20 s, exit) | ~1 min each | 3 | VACANT/OCCUPIED phases from planned cues |

Total: about 2.5 hours including set-up and breaks. Repeat the whole block on a second day if
one more visit is affordable.

## Label protocol

- Participant keeps a timestamped log (phone clock photo-synced to host clock at start/end).
- Trial boundaries recorded as host_ns from the acquisition journal, not wall clock.
- Radar moving energy is logged alongside as a weak-label cross-check only (it detects motion,
  not stationary presence; it is not ground truth).
- Note confounders in the log: lighting changes, fan/HVAC, other people in adjacent rooms.

## Analysis once labels exist

1. Deployed RF (unadapted) macro F1 and occupancy accuracy/FPR on the bedroom trials.
2. Session-robust normalization variant (median/IQR from the bedroom session's own windows,
   labels unused), mirroring run-03's external-cohort adaptation.
3. Per-class shift table vs the original-room cohort (same scalar set as run-03).
4. LYING windows are reported separately; do not fold them into STATIONARY metrics silently.
"""


# ----------------------------------------------------------------- study

def run(recordings, bedroom, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out/"figures").mkdir()
    started = time.time()

    print("loading original-room labeled windows", flush=True)
    x_empty, meta = load_original_empty(recordings)
    print("original EMPTY windows", len(x_empty), flush=True)

    print("parsing bedroom baseline (streaming)", flush=True)
    radar2_dir = Path(bedroom)/"radar2"
    radar1_dir = Path(bedroom)/"radar1"
    points = parse_bedroom_csi(radar2_dir/"events.jsonl")
    if not points:
        raise ValueError("No CSI packets in bedroom baseline")
    stream = S.Stream(points)
    windows = bedroom_windows(points, stream)
    if not windows:
        raise ValueError("No usable bedroom windows")
    for w in windows:
        w["fold_all"] = meta["fold"].transform(w["aux"])
    x_bed = np.stack([S.vector(w, w["fold_all"], GROUPS) for w in windows])
    packets = [w["packets"] for w in windows]
    span_s = (stream.host[-1]-stream.host[0])/1e9
    print("bedroom windows", len(windows), "packets/window median", float(np.median(packets)), flush=True)

    # Bedroom self-referenced background change (unsupervised: bedroom's own windows as reference).
    self_fold = S.FoldTransform().fit([w["aux"] for w in windows], [0]*len(windows))
    for w in windows:
        w["change_self_db"] = float(self_fold.transform(w["aux"])["bg"][0])

    ends = [w["end_ns"] for w in windows]
    radar = {}
    for sid, d in (("radar1", radar1_dir), ("radar2", radar2_dir)):
        events = parse_radar_events(d/"events.jsonl", sid)
        radar[sid] = radar_window_means(events, ends)
        print(sid, "frames", len(events), flush=True)

    # Analysis 2: distribution shift
    shift = feature_shift(x_empty, x_bed)
    abs_shift = [abs(d["standardized_mean_shift"]) for d in shift if d["standardized_mean_shift"] is not None]
    kss = [d["ks"] for d in shift if d["ks"] is not None]
    pca_info = plot_pca_shift(x_empty, x_bed, out/"figures")
    plot_feature_shift(shift, out/"figures")

    # Analysis 3: consistency check
    thr_motion = meta["motion_p95_empty"]
    thr_change = float(np.median(list(meta["block_change_p95_empty"].values())))
    consistency = dict(
        basis=("Mirrors run-03's unsupervised per-session approach: the bedroom session is normalized against its own "
               "reference (median window of the bedroom session itself, labels unused), and original-room EMPTY p95 "
               "thresholds are applied without any bedroom labels."),
        windows=len(windows),
        motion_threshold=thr_motion,
        fraction_motion_above_empty_p95=float(np.mean([w["motion"] > thr_motion for w in windows])),
        median_motion_index=float(np.median([w["motion"] for w in windows])),
        change_threshold_db=thr_change,
        fraction_change_above_block_p95=float(np.mean([w["change_self_db"] > thr_change for w in windows])),
        median_change_db=float(np.median([w["change_self_db"] for w in windows])))
    # Early-segment observation: the first ~90 s shows strongly elevated CSI motion with radar
    # energy firing (operator egress/setup is the likely cause; unverified). Split the fraction.
    t0 = windows[0]["end_ns"]
    tt = np.array([(w["end_ns"]-t0)/1e9 for w in windows])
    mm = np.array([w["motion"] for w in windows])
    early, late = tt < 90, tt >= 90
    consistency["segments"] = dict(
        note=("Post-hoc split after the timeline showed elevated motion and radar energy in the first ~90 s "
              "(operator egress/setup suspected, not verified). The elevated fraction persists after it, so the "
              "high overall fraction is dominated by threshold non-transfer, not only by the early segment."),
        first_90s=dict(windows=int(early.sum()), fraction_motion_above_empty_p95=float((mm[early] > thr_motion).mean()),
                       median_motion_index=float(np.median(mm[early]))),
        after_90s=dict(windows=int(late.sum()), fraction_motion_above_empty_p95=float((mm[late] > thr_motion).mean()),
                       median_motion_index=float(np.median(mm[late]))))

    # Analysis 4: motion index vs radar weak labels
    corr = {}
    radar_energy = {}
    for sid in ("radar1", "radar2"):
        pairs = [(v, w["motion"]) for v, w in zip(radar[sid], windows) if v is not None]
        if pairs:
            e, m = map(np.array, zip(*pairs))
            corr[f"{sid}:motion_index"] = dict(spearman=S.spearman(m, e), windows=len(pairs))
            radar_energy[sid] = dict(median_window_mean_moving_energy=float(np.median(e)),
                                     fraction_windows_energy_above_0=float((e > 0).mean()))
    plot_bedroom_timeline(windows, radar, thr_motion, thr_change, out/"figures")
    plot_motion_vs_radar(windows, radar, out/"figures")

    report = dict(
        schema="phantom-wifi-crossroom-v1",
        status="UNSUPERVISED_WEAK_LABEL_ONLY",
        caveat=("Bedroom data is unlabeled. Labeled cross-room accuracy is NOT MEASURED. Bedroom baseline is "
                "operator-reported empty/sealed; that is an assumption, not a measurement. No deployment change."),
        seed=SEED, python=platform.python_version(),
        headline=dict(
            labeled_crossroom_accuracy="NOT_MEASURED",
            reason=("The bedroom recordings have no activity labels. Measuring cross-room accuracy requires labeled "
                    "bedroom trials (section 5). All analyses below are unsupervised or use radar weak labels.")),
        original_room=dict(recordings=str(recordings), trials=meta["trials"], windows_total=meta["windows_total"],
                           empty_windows=meta["empty_windows"], empty_trials=meta["empty_trials"],
                           excluded=[e["recording_id"] for e in meta["excluded"]]),
        bedroom=dict(baseline=str(bedroom), csi_packets=len(points), csi_span_s=span_s,
                     csi_rate_hz=len(points)/max(span_s, 1e-9), windows=len(windows),
                     median_packets_per_window=float(np.median(packets)),
                     min_packets_per_window=int(min(packets)), max_packets_per_window=int(max(packets)),
                     window_s=WINDOW_NS/1e9, hop_s=HOP_NS/1e9,
                     operator_reported="empty/sealed (assumption, not a label)"),
        shift=dict(n_features=len(feature_names()), ref_windows=len(x_empty), bedroom_windows=len(x_bed),
                   top=shift[:15], all=shift, pca=pca_info,
                   summary=dict(median_abs_standardized_shift=float(np.median(abs_shift)),
                                p90_abs_standardized_shift=float(np.quantile(abs_shift, .9)),
                                max_abs_standardized_shift=float(max(abs_shift)),
                                median_ks=float(np.median(kss)), max_ks=float(max(kss)))),
        consistency=consistency,
        radar=dict(caveat=("Radar moving energy is a weak label from a different sensor, not ground truth: it detects "
                           "motion, not the presence of a stationary person, and has its own error modes. The room was "
                           "operator-reported empty, so low energies are expected but not verified."),
                   correlation=corr, energy_summary=radar_energy,
                   frames={sid: sum(v is not None for v in radar[sid]) for sid in radar}),
        trial_plan_summary=[
            "empty 10 min x2; seated-still 5 min x2; standing-still 5 min x2; slow walking on a fixed path 5 min x2; "
            "lying in bed 10 min x2; entry/exit transitions x3.",
            "Labels from a participant-kept timestamped log (clock photo-synced to host); radar weak labels as cross-check.",
            "CSI rate: adopted rate per Phase 2 decision, constant within the cohort.",
        ],
        assumptions=[
            "Bedroom baseline room state is operator-reported empty/sealed; not independently verified.",
            "Radar moving energy is a weak label (motion, not stationary presence), not ground truth.",
            "Original-room EMPTY p95 thresholds are within-session statistics and may not transfer across rooms.",
            "Windows overlap (1 s hop), so fractions and correlations are of overlapping windows.",
            "FoldTransform (PCA + background reference) is fit on original-room windows only; bedroom is transformed, never fit.",
            "Same-block original-room thresholds are in-sample and therefore optimistic (mirrors run-03).",
            "Bedroom CSI is the deployed 5 Hz text format; the newer CSI_B64 compact format is not exercised here.",
        ],
        runtime_s=time.time()-started)

    (out/"results.json").write_text(json.dumps(report, indent=2, default=float)+"\n")
    (out/"REPORT.md").write_text(render(report))
    (out/"TRIAL_PLAN.md").write_text(TRIAL_PLAN)
    print("done", round(report["runtime_s"], 1), "s", flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recordings", type=Path, default=Path("recordings/phase7/P7-S01"))
    p.add_argument("--bedroom", type=Path, default=Path("recordings/bedroom")/BASELINE_SESSION)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    run(a.recordings, a.bedroom, a.output)
