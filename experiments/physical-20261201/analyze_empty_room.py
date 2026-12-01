"""P4 checkpoint: empty-room experiment deep analysis (Phase 1), exact replay.

Ground truth: markers.jsonl 01-empty-room (user left sensing area),
t_wall 1796137408.7676 .. 1796137491.8882.

Method: rebuild the engine's exact 4 s causal windows from the RAW
acquisition (radar2/events.jsonl carries CSI + radar2 + peripherals;
radar1/events.jsonl carries radar1) at every tick the live engine scored,
using the live module's own decoder/gridding/row builders. Then run the
packaged activity-v1 bundle and report csi-only / radar-only / fused
predictions plus LOF attribution and feature-shift decomposition.

Read-only on all recorded data. Never touches the frozen classroom test set.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from phantom_activity_live import decode_csi, radar_vec  # noqa: E402
from phantom_activity_model import ActivityModel  # noqa: E402
from phantom_rep_study_classroom import REPS, trial_grid  # noqa: E402

BUNDLE = ROOT / "models" / "activity-v1"
ACQ = ROOT / "recordings" / "bedroom" / "acquisition-20261201T145107Z-physical-validation"
PREDICTIONS = Path(__file__).parent / "live-predictions.jsonl"
OUT = Path(__file__).parent / "empty-room-analysis.json"
WIN_NS = 4_000_000_000
T0W, T1W = 1796137408.7676249, 1796137491.888212  # marker window (wall)


def load_streams():
    """One pass over the acquisition; returns timestamped decoded streams."""
    csi, r1, r2, aux = [], [], [], []
    accel_xyz, light_adc = {}, {}
    decode_stats = Counter()
    for name, keep in (("radar1", True), ("radar2", False)):
        path = ACQ / name / "events.jsonl"
        with open(path) as fh:
            for line in fh:
                d = json.loads(line)
                kind = d.get("kind")
                p = d.get("payload") or {}
                t = p.get("host_ns")
                if t is None:
                    continue
                if kind == "csi_packet":
                    z, verified = decode_csi(p.get("raw_hex") or "")
                    if z is not None:
                        csi.append((int(t), z))
                        decode_stats["crc_verified" if verified else "legacy"] += 1
                    else:
                        decode_stats["undecodable"] += 1
                elif kind == "packet":
                    vec = radar_vec(p.get("values"))
                    (r1 if keep else r2).append((int(t), vec))
                elif kind == "peripheral_packet":
                    vals = p.get("values") or {}
                    a = (vals.get("accelerometer1") or {}).get("xyz_m_s2")
                    l = (vals.get("light1") or {}).get("adc_raw")
                    if a:
                        accel_xyz[int(t)] = a
                    if l is not None:
                        light_adc[int(t)] = l
    for t, a in accel_xyz.items():
        aux.append((t, [a[0], a[1], a[2], float(light_adc.get(t) or 0)]))
    for s in (csi, r1, r2, aux):
        s.sort(key=lambda x: x[0])
    return csi, r1, r2, aux, decode_stats


def window(stream, lo, hi):
    return [(t, v) for t, v in stream if lo <= t <= hi]


def main():
    model = ActivityModel.load(str(BUNDLE))
    b = model.b
    cache = np.load(BUNDLE / "train-cache.npz", allow_pickle=True)
    Xtr, ytr = cache["X"], cache["y"]

    ticks = []
    rows = []
    with open(PREDICTIONS) as fh:
        for line in fh:
            r = json.loads(line)
            if T0W <= r["t_wall"] <= T1W:
                ticks.append(int(r["t_mono_ns"]))
                rows.append(r)
    print(f"live-scored ticks in marker window: {len(ticks)}")

    print("loading raw acquisition streams (one pass, ~120 MB)...")
    csi, r1, r2, aux, decode_stats = load_streams()
    print(f"  csi packets: {len(csi)}  radar1: {len(r1)}  radar2: {len(r2)}  aux: {len(aux)}  decode: {dict(decode_stats)}")

    csi_t = np.array([t for t, _ in csi], dtype=np.int64)
    csi_z = np.stack([z for _, z in csi])

    blocks = {}
    off = 0
    dummy = np.zeros((80, 56), dtype=np.complex64)
    for name in ("common_mode", "pca", "norm_amp"):
        n = len(REPS[name](dummy, model.ctx))
        blocks[name] = slice(off, off + n)
        off += n

    scaler = b["scalers"]["csi"]
    Xs = scaler.transform(Xtr)
    classes = sorted(set(ytr.tolist()))
    class_stats = {c: dict(mean=Xs[ytr == c].mean(axis=0)) for c in classes}

    preds = {v: {h: Counter() for h in ("occ", "count", "cls3", "movement")} for v in ("csi", "radar", "fused")}
    novel_scores, feats, fused_feats, radar_stats = [], [], [], []
    skipped = Counter()
    for end_ns in ticks:
        lo = end_ns - WIN_NS
        m = (csi_t >= lo) & (csi_t <= end_ns)
        ts, zs = csi_t[m], csi_z[m]
        if len(ts) < 12:
            skipped["too_few_packets"] += 1
            continue
        _g, gz, mask = trial_grid(np.stack(zs), ts)
        coverage = float(mask.mean()) if mask is not None and len(mask) else 0.0
        if gz is None or coverage < 0.7 or not np.isfinite(gz).all():
            skipped["coverage"] += 1
            continue
        wr1 = window(r1, lo, end_ns)
        wr2 = window(r2, lo, end_ns)
        waux = window(aux, lo, end_ns)
        out = model.predict(
            gz,
            [v for _, v in wr1], [v for _, v in wr2],
            [t for t, _ in wr1], [t for t, _ in wr2],
            [v for _, v in waux],
        )
        for view in ("csi", "radar", "fused"):
            for head in ("occ", "count", "cls3", "movement"):
                p = out["views"].get(view, {}).get(head)
                if p:
                    preds[view][head][p["pred"]] += 1
        novel_scores.append(out["novelty"]["score"])
        cf = model.csi_features(gz)
        feats.append(cf)
        rf = np.concatenate([model.radar_features([v for _, v in wr1], [t for t, _ in wr1]),
                             model.radar_features([v for _, v in wr2], [t for t, _ in wr2])])
        af = model.aux_features([v for _, v in waux])
        fused_feats.append(np.concatenate([cf, rf, af]))
        # raw radar behavior inside this window (hardware truth, not model)
        if wr1 and wr2:
            radar_stats.append(dict(
                r1_presence=float(np.mean([v[5] for _, v in wr1])),
                r2_presence=float(np.mean([v[5] for _, v in wr2])),
                r1_mvE=float(np.mean([v[1] for _, v in wr1])),
                r2_mvE=float(np.mean([v[1] for _, v in wr2])),
                r1_stE=float(np.mean([v[2] for _, v in wr1])),
                r2_stE=float(np.mean([v[2] for _, v in wr2])),
                r1_dist=float(np.mean([v[0] for _, v in wr1])),
                r2_dist=float(np.mean([v[0] for _, v in wr2])),
            ))

    print(f"replayed: {len(feats)}  skipped: {dict(skipped)}")
    F = np.stack(feats)
    Fs = scaler.transform(F)

    shift = {}
    for c in classes:
        per_block = {name: round(float(np.abs(Fs[:, sl].mean(axis=0) - class_stats[c]["mean"][sl]).mean()), 3)
                     for name, sl in blocks.items()}
        per_block["total"] = round(float(np.abs(Fs.mean(axis=0) - class_stats[c]["mean"]).mean()), 3)
        shift[c] = per_block
    centroid_dist = {c: round(float(np.linalg.norm(Fs.mean(axis=0) - class_stats[c]["mean"])), 3) for c in classes}

    carrier_detail = {}
    for name, sl in blocks.items():
        if name == "pca":
            continue
        delta = np.abs(Fs[:, sl].mean(axis=0) - class_stats["EMPTY"]["mean"][sl])
        mean_part = delta[:56]
        top = np.argsort(mean_part)[-8:][::-1]
        carrier_detail[name] = [dict(carrier=int(c), shift=round(float(mean_part[c]), 3)) for c in top]

    # LOF attribution on the REAL fused vectors (exact live inputs).
    lof, thr = b["lof"], float(b["lof_thr"])
    fs_scaler = b["scalers"]["fused"]
    empty_mean_feat = Xtr[ytr == "EMPTY"].mean(axis=0)
    FF = np.stack(fused_feats)

    def lof_vec(v):
        return float(-lof.score_samples(fs_scaler.transform(v.reshape(1, -1)))[0])

    fused_mean = FF.mean(axis=0)
    # Ablate modality blocks inside the real fused vector:
    #   csi->classroom-EMPTY mean (does CSI shift explain the score?)
    #   radar/aux->bedroom mean is identity; instead zero radar/aux AFTER
    #   standardization is invalid, so we compare against the classroom
    #   EMPTY csi with bedroom radar/aux intact.
    ab_csi = fused_mean.copy(); ab_csi[:240] = empty_mean_feat
    attribution = dict(
        real_fused_mean=round(lof_vec(fused_mean), 3),
        csi_replaced_with_classroom_empty=round(lof_vec(ab_csi), 3),
        note="if replacing CSI with classroom-EMPTY drops the score below threshold, "
             "the CSI domain shift drives novelty; otherwise radar/aux patterns do",
    )
    per_block_scores = {}
    for name, sl in blocks.items():
        f2 = fused_mean.copy(); f2[sl] = empty_mean_feat[sl]
        per_block_scores[name] = round(lof_vec(f2), 3)
    attribution["per_csi_block_replacement"] = per_block_scores

    rs = radar_stats
    radar_summary = {
        k: round(float(np.mean([r[k] for r in rs])), 3) for k in rs[0]
    } if rs else {}

    # Control: does the CSI occ head still say OCCUPIED on classroom EMPTY
    # training windows? (If yes, the head itself is broken; if no, the
    # bedroom CSI shift crosses its boundary.)
    empty_idx = ytr == "EMPTY"
    occ_head = b["heads"]["csi:occ"]
    ctrl_pred = Counter(str(p) for p in occ_head.predict(Xs[empty_idx]))
    ctrl_conf = None
    if hasattr(occ_head, "predict_proba"):
        ctrl_conf = round(float(occ_head.predict_proba(Xs[empty_idx]).max(axis=1).mean()), 4)
    control = dict(classroom_empty_occ_predictions=dict(ctrl_pred),
                   classroom_empty_occ_conf_mean=ctrl_conf,
                   classroom_empty_n=int(empty_idx.sum()))

    # Full fused-space attribution via the fused scaler's training means
    # (the classroom reference for radar/aux dims lives only here).
    mu, sd = fs_scaler.mean_, fs_scaler.scale_
    z_bed = (fused_mean - mu) / sd
    groups = dict(csi=slice(0, 240), radar=slice(240, 268), aux=slice(268, 274))
    group_shift = {g: round(float(np.abs(z_bed[sl]).mean()), 3) for g, sl in groups.items()}
    top_dims = np.argsort(np.abs(z_bed))[-12:][::-1]
    dim_names = []
    for name, sl in blocks.items():
        dim_names += [f"csi_{name}_{j}" for j in range(sl.stop - sl.start)]
    dim_names += [f"radar{1 + i // 14}_f{i % 14}" for i in range(28)]
    dim_names += [f"aux_{i}" for i in range(6)]
    top_shifted_dims = [dict(feature=dim_names[i], z=round(float(z_bed[i]), 2)) for i in top_dims]
    ab_radar_aux = fused_mean.copy(); ab_radar_aux[240:] = mu[240:]
    ab_csi2 = fused_mean.copy(); ab_csi2[:240] = mu[:240]
    attribution.update(dict(
        radar_aux_replaced_with_train_mean=round(lof_vec(ab_radar_aux), 3),
        csi_replaced_with_train_mean=round(lof_vec(ab_csi2), 3),
        group_abs_z_shift=group_shift,
        top_shifted_dims=top_shifted_dims,
    ))

    out = dict(
        ticks=len(ticks), replayed=len(feats), skipped=dict(skipped),
        csi_decode=dict(decode_stats),
        per_view_predictions={v: {h: dict(c) for h, c in hd.items()} for v, hd in preds.items()},
        replay_novelty=dict(
            threshold=thr,
            med=round(float(np.median(novel_scores)), 3),
            p90=round(float(np.percentile(novel_scores, 90)), 3),
            max=round(float(max(novel_scores)), 3),
            false_novel_rate=round(float(np.mean([s > thr for s in novel_scores])), 4),
        ),
        blocks={k: [v.start, v.stop] for k, v in blocks.items()},
        standardized_shift_vs_class=shift,
        centroid_distance_csi_space=centroid_dist,
        top_shifted_carriers_vs_EMPTY=carrier_detail,
        lof_attribution_real_fused=attribution,
        radar_window_summary=radar_summary,
        occ_head_control=control,
    )
    OUT.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out["per_view_predictions"], indent=1))
    print("replay novelty:", out["replay_novelty"])
    print("shift vs EMPTY:", shift["EMPTY"])
    print("shift vs STATIONARY:", shift["STATIONARY"])
    print("centroid distances:", centroid_dist)
    print("top carriers:", json.dumps(carrier_detail)[:500])
    print("LOF attribution (real fused):", attribution)
    print("radar window summary:", radar_summary)
    print("occ-head control (classroom EMPTY):", control)
    print("saved ->", OUT)


if __name__ == "__main__":
    main()
