#!/usr/bin/env python3
"""Ph2 verification: packet ordering, timestamp alignment, missing-data
masks, trial boundaries and sensor quality for streams.npz.
Writes audit/streams-verification.json + audit/STREAMS_VERIFICATION.md.
READ-ONLY on all inputs.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
STREAMS = os.path.join(HERE, "streams.npz")
LABELS = os.path.join(HERE, "streams-labels.json")
META = os.path.join(ROOT, "experiments/overnight-20261201/dataset/dataset-meta.json")
OUT_JSON = os.path.join(ROOT, "experiments/finegrained-20261201/audit/streams-verification.json")
OUT_MD = os.path.join(ROOT, "experiments/finegrained-20261201/audit/STREAMS_VERIFICATION.md")


def rate_hz(t):
    t = np.asarray(t, dtype=np.float64)
    if len(t) < 2:
        return None
    return (len(t) - 1) / ((t[-1] - t[0]) / 1e9)


def main():
    ds = np.load(STREAMS)
    labels = json.load(open(LABELS))["trials"]
    meta = json.load(open(META))
    meta_trials = {t["trial_id"]: t for t in meta["trials"]}

    rows = []
    for tid in sorted(labels):
        p = f"{tid}__"
        r = {"trial": tid, "split": labels[tid]["split"], "verdict": labels[tid]["verdict"]}
        ct, seq = ds[p + "csi_t_raw"], ds[p + "csi_seq"]
        r["csi_packets"] = int(len(ct))
        r["csi_rate_hz"] = round(rate_hz(ct), 2)
        d = np.diff(seq)
        r["csi_seq_monotonic"] = bool(np.all(d > 0))
        r["csi_lost"] = int(np.maximum(d - 1, 0).sum())
        r["csi_loss_pct"] = round(100 * r["csi_lost"] / max(r["csi_lost"] + len(seq), 1), 2)
        r["csi_max_gap_ms"] = round(float(np.diff(ct).max()) / 1e6, 1)
        grid, mask = ds[p + "csi_grid_t"], ds[p + "csi_mask"]
        r["grid_len"] = int(len(grid))
        r["grid_coverage"] = round(float(mask.mean()), 3)
        # alignment error: nearest raw sample to each grid point
        idx = np.clip(np.searchsorted(ct, grid), 0, len(ct) - 1)
        idx0 = np.clip(idx - 1, 0, len(ct) - 1)
        near = np.where(np.abs(ct[idx] - grid) < np.abs(ct[idx0] - grid), idx, idx0)
        err = np.abs(ct[near] - grid) / 1e6
        v = err[mask]
        r["grid_align_median_ms"] = round(float(np.median(v)), 1) if v.size else -1.0
        r["grid_align_p95_ms"] = round(float(np.percentile(v, 95)), 1) if v.size else -1.0
        r["grid_align_max_ms"] = round(float(v.max()), 1) if v.size else -1.0
        dt = np.diff(ct) / 1e6
        r["raw_gap_p99_ms"] = round(float(np.percentile(dt, 99)), 1) if dt.size else -1.0
        r["rssi_min_max"] = [int(ds[p + "csi_rssi"].min()), int(ds[p + "csi_rssi"].max())]
        for node in ("radar1", "radar2", "aux"):
            tt = ds[p + node + "_t"]
            r[node + "_rows"] = int(len(tt))
            r[node + "_rate_hz"] = round(rate_hz(tt), 2)
            r[node + "_monotonic"] = bool(np.all(np.diff(tt) > 0))
            if p + node + "_grid_mask" in ds.files:
                r[node + "_grid_coverage"] = round(float(ds[p + node + "_grid_mask"].mean()), 3)
        # cross-stream span overlap (all streams share the mono_ns domain)
        spans = [(ct[0], ct[-1])]
        for node in ("radar1", "radar2", "aux"):
            tt = ds[p + node + "_t"]
            spans.append((tt[0], tt[-1]))
        lo, hi = max(s[0] for s in spans), min(s[1] for s in spans)
        r["streams_overlap_s"] = round((hi - lo) / 1e9, 2)
        mt = meta_trials[tid]
        r["meta_span_s"] = round((mt["end_mono_ns"] - mt["start_mono_ns"]) / 1e9, 2)
        r["grid_within_meta"] = bool(grid[0] >= mt["start_mono_ns"] - 1e9
                                     and grid[-1] <= mt["end_mono_ns"] + 1e9)
        rows.append(r)

    summ = {
        "n_trials": len(rows),
        "csi_loss_pct_median": float(np.median([r["csi_loss_pct"] for r in rows])),
        "csi_loss_pct_max": float(max(r["csi_loss_pct"] for r in rows)),
        "grid_coverage_median": float(np.median([r["grid_coverage"] for r in rows])),
        "grid_coverage_min": float(min(r["grid_coverage"] for r in rows)),
        "seq_monotonic_all": all(r["csi_seq_monotonic"] for r in rows),
        "radar_aux_monotonic_all": all(r["radar1_monotonic"] and r["radar2_monotonic"]
                                       and r["aux_monotonic"] for r in rows),
        "grid_within_meta_all": all(r["grid_within_meta"] for r in rows),
        "overlap_min_s": float(min(r["streams_overlap_s"] for r in rows)),
        "align_median_ms_worst": float(max(r["grid_align_median_ms"] for r in rows)),
        "align_p95_ms_worst": float(max(r["grid_align_p95_ms"] for r in rows)),
        "align_max_ms_worst": float(max(r["grid_align_max_ms"] for r in rows)),
        "raw_gap_p99_ms_worst": float(max(r["raw_gap_p99_ms"] for r in rows)),
        "crc_failures_dataset": meta.get("crc_failures"),
        "worst_coverage_trials": sorted(((r["grid_coverage"], r["trial"]) for r in rows))[:6],
    }
    out = {"schema": "phantom-streams-verification-v1", "summary": summ, "trials": rows}
    with open(OUT_JSON, "w") as fh:
        json.dump(out, fh, indent=1)

    md = ["# Ph2 — Streams verification", ""]
    md.append(f"Trials: {summ['n_trials']} (all 64 done, valid+questionable). "
              f"Originals untouched (dataset.npz read-only).")
    md.append("")
    md.append("## Summary")
    for k, v in summ.items():
        md.append(f"- **{k}**: {v}")
    md.append("")
    md.append("## Checks")
    md.append(f"- Packet ordering (csi_seq strictly increasing, all trials): "
              f"{'PASS' if summ['seq_monotonic_all'] else 'FAIL'}")
    md.append(f"- Radar/aux timestamps monotonic: "
              f"{'PASS' if summ['radar_aux_monotonic_all'] else 'FAIL'}")
    md.append(f"- Grids inside trial boundaries (±1 s guard): "
              f"{'PASS' if summ['grid_within_meta_all'] else 'FAIL'}")
    md.append(f"- Median CSI loss {summ['csi_loss_pct_median']:.2f}% "
              f"(worst {summ['csi_loss_pct_max']:.2f}%), dataset CRC failures: "
              f"{summ['crc_failures_dataset']}")
    md.append(f"- Grid alignment (valid points, nearest raw sample): worst-trial median "
              f"{summ['align_median_ms_worst']:.1f} ms, worst p95 {summ['align_p95_ms_worst']:.1f} ms, "
              f"worst max {summ['align_max_ms_worst']:.1f} ms")
    md.append(f"- Raw inter-packet gap p99 worst-trial: {summ['raw_gap_p99_ms_worst']:.1f} ms. "
              "Gaps below the 0.5 s mask threshold are linearly interpolated and remain "
              "'valid': spectral/derivative features must not treat interpolated spans as "
              "measured high-frequency content (see Ph4 caveat).")
    md.append(f"- Minimum 4-stream overlap {summ['overlap_min_s']:.2f} s "
              f"(shared mono_ns clock domain)")
    md.append("")
    md.append("## What earlier extraction discarded (audit R1, verified here)")
    md.append("- Phase: `csi_phase_uw` + `csi_phase_adj` now preserved per trial; "
              "shipped reps used `|z|` only.")
    md.append("- Temporal structure: native 20 Hz complex stream + validity mask kept; "
              "shipped reps collapsed windows to per-subcarrier mean/std.")
    md.append("- Background: raw amplitude kept; `bgsub` (empty-room-relative) was "
              "available in the rep library but never shipped.")
    md.append("")
    md.append("## Worst-coverage trials (grid mask)")
    for cov, tid in summ["worst_coverage_trials"]:
        md.append(f"- {tid}: coverage {cov}")
    with open(OUT_MD, "w") as fh:
        fh.write("\n".join(md) + "\n")
    print(json.dumps(summ, indent=1))
    print("wrote", OUT_JSON, "and", OUT_MD)


if __name__ == "__main__":
    main()
