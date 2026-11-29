"""Phase 10 figures from a phantom_eval10 run folder: raw against filtered radar ranges, raw against stabilized zone
labels, and raw against stabilized heatmaps at chosen instants. Needs matplotlib (not used on the Pi 5)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import phantom_spatial as S  # noqa: E402

RADAR_NAME = dict(radar1="Radar 1 (TX board)", radar2="Radar 2 (RX board)")
MODE_COLOR = dict(STILL="#4c72b0", SETTLING="#dd8452", MOVING="#c44e52")


def text(label):
    if not label:
        return "none"
    return label[0] if len(label) == 1 else " / ".join(label)


def range_figure(rid, run, out, title_extra=""):
    rows, frames = run["rows"], run["frames"]
    fig, axes = plt.subplots(4, 1, figsize=(13, 11), sharex=True, gridspec_kw=dict(height_ratios=[3, 3, 2, .5]))
    for ax, r in zip(axes[:2], ("radar1", "radar2")):
        f = np.array([[x[0], np.nan if x[1] is None else x[1]/100, np.nan if x[2] is None else x[2]/100,
                       np.nan if x[3] is None else x[3]/100, np.nan if x[4] is None else x[4],
                       np.nan if x[5] is None else x[5], np.nan if x[6] is None else x[6]] for x in frames[r]], float)
        if len(f):
            ax.plot(f[:, 0], f[:, 1], ".", ms=3, c="tab:green", label="raw stationary-target range")
            ax.plot(f[:, 0], f[:, 2], ".", ms=3, c="tab:orange", alpha=.7, label="raw moving-target range")
            ax.plot(f[:, 0], f[:, 3], "-", lw=.8, c="0.55", label="raw detection distance")
            ax.plot(f[:, 0], f[:, 6], "x", ms=3, c="tab:purple", alpha=.6, label="competing hypothesis")
            ax.fill_between(f[:, 0], f[:, 4]-2*f[:, 5], f[:, 4]+2*f[:, 5], color="tab:blue", alpha=.15, lw=0)
            ax.plot(f[:, 0], f[:, 4], "-", lw=1.6, c="tab:blue", label="phase 10 filtered track (±2σ)")
        p9 = np.array([[x["s"], x[r]["phase9_m"] if x[r]["engaged"] and x[r]["phase9_m"] is not None else np.nan]
                       for x in rows], float)
        if len(p9):
            ax.step(p9[:, 0], p9[:, 1], where="post", lw=1.2, c="k", ls="--", label="phase 9 input (1 s mean detection distance)")
        for g in np.arange(S.GATE_M, 6.01, S.GATE_M):
            ax.axhline(g, c="0.85", lw=.5, zorder=0)
        ax.set_ylim(0, 6.2)
        ax.set_ylabel(f"{RADAR_NAME[r]}\nrange (m)")
        ax.legend(loc="upper right", fontsize=7, ncol=3)
    ax = axes[2]
    labels = sorted({text(x["raw"]) for x in rows if x["raw"]} | {text(x["stable"]) for x in rows if x["stable"]})
    idx = {k: i for i, k in enumerate(labels)}
    t = [x["s"] for x in rows]
    ax.plot(t, [idx[text(x["raw"])] if x["raw"] else np.nan for x in rows], "o", ms=4, c="tab:red", alpha=.6,
            label="phase 9 raw zone")
    ax.step(t, [idx[text(x["stable"])] if x["stable"] else np.nan for x in rows], where="post", lw=2.2, c="tab:blue",
            label="phase 10 stabilized zone")
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.legend(loc="upper right", fontsize=7)
    ax.set_ylabel("zone")
    ax = axes[3]
    for x, y in zip(rows, rows[1:]):
        ax.axvspan(x["s"], y["s"], color=MODE_COLOR.get(x["mode"], "0.8"), lw=0)
    ax.set_yticks([])
    ax.set_ylabel("mode", rotation=0, ha="right", va="center")
    ax.set_xlabel("seconds into the recording   (activity mode: blue STILL, orange SETTLING, red MOVING)")
    axes[0].set_title(f"{rid}: raw against filtered radar ranges and zone labels{title_extra}")
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)


def changes_figure(ev, out):
    trials = [(k, v) for k, v in ev["trials"].items() if v["role"] in ("still", "supplementary_still", "walking")]
    names = [k.replace("-A01", "").replace("-A02", "") for k, _ in trials]
    raw = [v["raw"]["per_min"] or 0 for _, v in trials]
    st = [v["stable"]["per_min"] or 0 for _, v in trials]
    x = np.arange(len(trials))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(x-.2, raw, .4, color="tab:red", label="phase 9 raw")
    ax.bar(x+.2, st, .4, color="tab:blue", label="phase 10 stabilized")
    for i, (a, b) in enumerate(zip(raw, st)):
        ax.text(i-.2, a+.8, f"{a:.0f}", ha="center", fontsize=8)
        ax.text(i+.2, b+.8, f"{b:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x, names, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("zone changes per minute")
    ax.set_title("Zone label changes per minute (STATIONARY trials: the person was told to stand still; "
                 "WALKING: walking throughout)", fontsize=9)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)


def heatmap_figure(snaps, room, out):
    """snaps: list of (title, raw_estimate, stable_estimate)."""
    fig, axes = plt.subplots(len(snaps), 2, figsize=(10, 4.2*len(snaps)), squeeze=False)
    cm = S.CELL_M
    for row, (title, e9, e10) in zip(axes, snaps):
        for ax, kind in zip(row, ("raw", "stable")):
            ax.add_patch(plt.Rectangle((0, 0), room["width_m"], room["depth_m"], fill=False, lw=1.5))
            for k, s in room["sensors"].items():
                ax.plot(s["x_m"], s["y_m"], "k^", ms=8)
                ax.text(s["x_m"]+.08, s["y_m"]+.08, "R1" if k == "radar1" else "R2", fontsize=8)
            if kind == "raw" and e9:
                for x, y in e9.get("cells") or []:
                    ax.add_patch(plt.Rectangle((x, y), cm, cm, color="tab:red", alpha=.45, lw=0))
                ax.set_title(f"{title}\nphase 9 raw: {e9.get('summary', '')}", fontsize=8)
            elif kind == "stable" and e10:
                for x, y, v, cred in e10["cells"]:
                    ax.add_patch(plt.Rectangle((x, y), cm, cm, color="tab:blue", alpha=.1+.8*v, lw=0))
                    if cred:
                        ax.add_patch(plt.Rectangle((x, y), cm, cm, fill=False, ec="navy", lw=.3))
                ax.set_title(f"{title}\nphase 10 stabilized: {e10['label']} (mode {e10['mode']}, "
                             f"80% region {e10['credible_area_m2']} m²)", fontsize=8)
            else:
                ax.set_title(f"{title}\n{kind}: no estimate", fontsize=8)
            c, rws = room["zones"]["columns"], room["zones"]["rows"]
            for i in range(1, c):
                ax.axvline(room["width_m"]*i/c, c="0.6", lw=.6, ls=":")
            for j in range(1, rws):
                ax.axhline(room["depth_m"]*j/rws, c="0.6", lw=.6, ls=":")
            ax.set_xlim(-1, room["width_m"]+1)
            ax.set_ylim(-1, room["depth_m"]+1)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
    fig.suptitle("Raw (phase 9) and stabilized (phase 10) heatmaps at the same decisions; ILLUSTRATIVE layout",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)


def snapshots(deployment, recordings, rid, times_s):
    """Replays one trial through Live9 and returns the raw and stabilized estimates at the chosen instants."""
    import phantom_eval9 as E9
    app = E9.app_for(deployment, recordings)
    trial = app.trials[rid]
    with app.lock:
        app.tamper, app.sim = None, dict(missing=[], csi_drop=0., blind=None)
        app.fake_clock[0] = 0
        app.set_replay(rid, 1.)
    out, k, want = [], 1, sorted(times_s)
    while want and k*app.interval_ns < trial["end_ns"]-trial["start_ns"]:
        at = k*app.interval_ns
        k += 1
        app.fake_clock[0] = at
        app.decide_once()
        if want and at/1e9 >= want[0]-1e-6:
            p9 = app.p9
            out.append((f"{rid} at {at/1e9:.1f} s", p9["estimate"], p9.get("estimate10")))
            want.pop(0)
    return out, app.room.room


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="phantom_eval10 output folder")
    p.add_argument("--deployment", type=Path, help="Phase 8 run folder (for heatmap snapshots)")
    p.add_argument("--recordings", type=Path, help="Guided session folder (for heatmap snapshots)")
    p.add_argument("--snapshot", action="append", default=[], help="TRIAL:SECONDS[,SECONDS...] heatmap instants")
    p.add_argument("--live", type=Path, action="append", default=[], help="Live replay JSON (rows and frames)")
    p.add_argument("--live-window", type=float, nargs=2, help="Seconds into the live replay to plot")
    args = p.parse_args()
    figs = args.run/"figures"
    figs.mkdir(exist_ok=True)
    ev = json.loads((args.run/"evaluation.json").read_text())
    runs = json.loads((args.run/"decisions-trials.json").read_text())
    changes_figure(ev, figs/"zone-changes.png")
    for rid, v in ev["trials"].items():
        if v["role"] != "empty":
            range_figure(rid, runs[rid], figs/f"ranges-{rid}.png")
    for path in args.live:
        j = json.loads(path.read_text())
        if args.live_window:
            lo, hi = args.live_window
            j = dict(rows=[r for r in j["rows"] if lo <= r["s"] <= hi],
                     frames={k: [f for f in v if lo <= f[0] <= hi] for k, v in j["frames"].items()})
        range_figure(path.stem, j, figs/f"ranges-{path.stem}.png", " (LIVE, unlabeled)")
    snaps, room = [], None
    for s in args.snapshot:
        rid, ts = s.split(":")
        got, room = snapshots(args.deployment, args.recordings, rid, [float(x) for x in ts.split(",")])
        snaps += got
    if snaps:
        heatmap_figure(snaps, room, figs/"heatmaps-side-by-side.png")
    print("\n".join(sorted(str(p) for p in figs.iterdir())))


if __name__ == "__main__":
    main()
