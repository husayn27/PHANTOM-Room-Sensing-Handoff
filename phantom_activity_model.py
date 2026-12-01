"""Phase 1: loader + inference API for the packaged activity bundle.

Usage:
    model = ActivityModel.load("models/activity-v1")
    out = model.predict(csi_z[T,56] complex, radar1_rows[[6]...], radar2_rows)

- Loads bundle.joblib only after sha256 verification against checkpoint.json.
- Deterministic: same inputs -> same outputs across process restarts.
- Feature extraction mirrors the evaluated offline pipeline exactly:
  common_mode + pca + norm_amp on a 4 s / 20 Hz CSI window; radar window stats
  (13 per board); fused = concat. Views: csi / radar / fused.
- No retraining at load time. The frozen classroom test set is never touched.
"""
import hashlib
import json
import os
import time

import joblib
import numpy as np

from phantom_rep_study_classroom import REPS

BUNDLE_SCHEMA = "phantom-activity-bundle-v1"
REPS_USED = ("common_mode", "pca", "norm_amp")
FS = 20.0
WIN_S = 4.0


class ActivityModel:
    def __init__(self, bundle, meta):
        self.b = bundle
        self.meta = meta
        self.labels = bundle["labels"]
        self.ctx = dict(bundle["pca_ctx"])
        self.feature_spec = bundle["feature_spec"]

    @classmethod
    def load(cls, folder):
        with open(os.path.join(folder, "checkpoint.json")) as fh:
            meta = json.load(fh)
        path = os.path.join(folder, meta["file"])
        with open(path, "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()
        if digest != meta["sha256"]:
            raise ValueError("bundle sha256 mismatch: artifact corrupted or tampered")
        bundle = joblib.load(path)
        if bundle.get("schema") != BUNDLE_SCHEMA:
            raise ValueError(f"unsupported bundle schema {bundle.get('schema')!r}")
        return cls(bundle, meta)

    # ---------------------------------------------------------- features
    def csi_features(self, z_window):
        """z_window complex[T,56] on the uniform 20 Hz grid (already gridded)."""
        return np.concatenate([REPS[n](z_window, self.ctx) for n in REPS_USED])

    @staticmethod
    def radar_features(rows, times_ns=None):
        """rows: iterable of 6-vectors (dist_m, mvE, stE, mvFlag, stFlag, presence);
        times_ns: matching host timestamps (needed for the packet-rate feature).
        Produces the SAME 14-feature layout as phantom_heads_classroom.radar_feats."""
        if rows is None or len(rows) == 0:
            return np.zeros(14, dtype=np.float32)
        w = np.asarray(rows, dtype=np.float32)
        if w.ndim != 2 or w.shape[1] != 6:
            return np.zeros(14, dtype=np.float32)
        if times_ns is not None and len(times_ns) >= 2:
            span = max(1e-6, (times_ns[-1] - times_ns[0]) / 1e9)
        else:
            span = 1e-6
        return np.array([w[:, 0].mean(), w[:, 0].std(), w[:, 0].min(), w[:, 0].max(),
                         w[:, 1].mean(), w[:, 1].std(), w[:, 1].max(),
                         w[:, 2].mean(), w[:, 2].std(), w[:, 2].max(),
                         w[:, 3].mean(), w[:, 4].mean(), w[:, 5].mean(),
                         len(w) / span / 10.0], dtype=np.float32)

    # ---------------------------------------------------------- inference
    @staticmethod
    def aux_features(rows):
        """rows: iterable of [ax, ay, az (m/s^2), light_adc] 4-vectors.
        SAME layout as phantom_heads_classroom.aux_feats (6 features)."""
        if rows is None or len(rows) == 0:
            return np.zeros(6, dtype=np.float32)
        w = np.asarray(rows, dtype=np.float32)
        if w.ndim != 2 or w.shape[1] != 4:
            return np.zeros(6, dtype=np.float32)
        mag = np.sqrt((w[:, :3] ** 2).sum(axis=1))
        return np.array([mag.mean(), mag.std(), mag.max(),
                         w[:, 3].mean(), w[:, 3].std(), w[:, 3].max()], dtype=np.float32)

    def predict(self, z_window, radar1_rows, radar2_rows,
                radar1_times=None, radar2_times=None, aux_rows=None,
                views=("csi", "radar", "fused")):
        """One 4 s window -> full activity intelligence dict + per-view predictions."""
        t0 = time.perf_counter()
        csi = self.csi_features(z_window)
        rad = np.concatenate([self.radar_features(radar1_rows, radar1_times),
                              self.radar_features(radar2_rows, radar2_times)])
        aux = self.aux_features(aux_rows)
        feats = dict(csi=csi, radar=rad, fused=np.concatenate([csi, rad, aux]))
        out = dict(views={}, latency={})
        for view in views:
            if view not in feats:
                continue
            X = self.b["scalers"][view].transform(feats[view].reshape(1, -1))
            v = {}
            for head in ("occ", "count", "cls3", "movement"):
                m = self.b["heads"].get(f"{view}:{head}")
                if m is None:
                    continue
                t1 = time.perf_counter()
                pred = m.predict(X)[0]
                conf = None
                if hasattr(m, "predict_proba"):
                    try:
                        conf = float(m.predict_proba(X)[0].max())
                    except Exception:
                        conf = None
                v[head] = dict(pred=str(pred), conf=(round(conf, 4) if conf is not None else None))
                out["latency"][f"{view}:{head}_ms"] = round((time.perf_counter() - t1) * 1e3, 3)
            out["views"][view] = v
        # novelty + closest known (fused space, as evaluated)
        Xf = self.b["scalers"]["fused"].transform(feats["fused"].reshape(1, -1))
        t1 = time.perf_counter()
        score = float(-self.b["lof"].score_samples(Xf)[0])
        out["latency"]["lof_ms"] = round((time.perf_counter() - t1) * 1e3, 3)
        out["novelty"] = dict(score=round(score, 4), novel=bool(score > self.b["lof_thr"]),
                              threshold=round(self.b["lof_thr"], 4))
        dists = {c: float(np.linalg.norm(Xf[0] - ctr)) for c, ctr in self.b["centroids"].items()}
        closest = min(dists.items(), key=lambda kv: kv[1])
        out["closest_known"] = dict(cls3=closest[0], distance=round(closest[1], 4),
                                    distances={k: round(v, 4) for k, v in dists.items()})
        out["latency"]["total_ms"] = round((time.perf_counter() - t0) * 1e3, 3)
        return out


def load(folder="models/activity-v1"):
    return ActivityModel.load(folder)
