"""P5: interactive learning - candidate heads from user-labeled unknown events.

Rules enforced here (inherited from the overnight mission):
- Only USER-LABELED events are used. Predictions are never ground truth.
- The frozen test partition is never touched; candidate quality uses grouped CV
  on the train split plus the new events (each event = its own CV group).
- Candidate heads are CSI-view only: unknown events persist CSI context
  (z grids + pre packets), not radar/aux, so fused candidates are impossible
  without inventing data. This limitation is stated in every candidate report.
- Non-regression gate: the candidate's grouped-CV balanced accuracy on
  ORIGINAL-class windows must not drop below the archived checkpoint csi:cls3
  CV minus a fixed tolerance. No tuning loops: one architecture (the same as
  the deployed head), one evaluation.
"""
import json
import os
import time

import numpy as np

from phantom_activity_model import ActivityModel

CANDIDATE_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "models", "activity-candidates")
REGISTRY = os.path.join(CANDIDATE_ROOT, "registry.json")
MIN_EVENT_WINDOWS = 8            # per new class, across all its events
NONREGRESSION_TOLERANCE = 0.02   # vs archived csi:cls3 balanced_acc
_TRAIN_CACHE = None


def _train_cache(bundle_dir, meta_path, dataset_path):
    """Original train-split CSI features + labels, cached to disk (30 s rebuild)."""
    global _TRAIN_CACHE
    cache_path = os.path.join(bundle_dir, "train-cache.npz")
    if _TRAIN_CACHE is not None:
        return _TRAIN_CACHE
    if os.path.exists(cache_path):
        d = np.load(cache_path, allow_pickle=True)
        _TRAIN_CACHE = dict(X=d["X"], y=d["y"], groups=d["groups"],
                            pca_mu=d["pca_mu"], pca_v=d["pca_v"])
        return _TRAIN_CACHE
    from phantom_heads_classroom import build_windows
    import json as _json
    meta = _json.load(open(meta_path))
    ds = np.load(dataset_path)
    W, ctx = build_windows(meta, ds, ["common_mode", "pca", "norm_amp"], 4.0,
                           split="train", return_ctx=True)
    keep = [w for w in W if w["labels"].get("cls3") is not None]
    X = np.stack([w["X_csi"] for w in keep])
    y = np.array([w["labels"]["cls3"] for w in keep])
    groups = np.array([w["tid"] for w in keep])
    np.savez(cache_path, X=X, y=y, groups=groups,
             pca_mu=ctx["pca_mu"], pca_v=ctx["pca_v"])
    _TRAIN_CACHE = dict(X=X, y=y, groups=groups, pca_mu=ctx["pca_mu"], pca_v=ctx["pca_v"])
    return _TRAIN_CACHE


def event_features(model, event_dir, meta):
    """One labeled event -> (X rows, one per stored window). Drops NaN-padded
    rows (grid_pad=nan); windows need >= 70% real rows."""
    npz_path = os.path.join(event_dir, meta["event_id"] + ".npz")
    if not os.path.exists(npz_path):
        return None
    z = np.load(npz_path)["z"]  # (n_windows, grid, 56) complex64, NaN-padded
    rows = []
    for g in z:
        real = g[~np.isnan(g.real).any(axis=1)]
        if len(real) < int(0.7 * z.shape[1]):
            continue
        rows.append(model.csi_features(real))
    return np.stack(rows) if rows else None


def load_labeled_events(model, events_dir):
    """-> (X, y, groups, summaries) over events with status=labeled."""
    from phantom_activity_live import EventRecorder
    rec = EventRecorder(events_dir)
    Xs, ys, gs, sums = [], [], [], []
    for meta in rec.list():
        if meta.get("status") != "labeled" or not meta.get("label"):
            continue
        X = event_features(model, events_dir, meta)
        if X is None or len(X) == 0:
            sums.append(dict(event_id=meta["event_id"], skipped="no usable windows"))
            continue
        Xs.append(X)
        ys += [meta["label"]] * len(X)
        gs += [meta["event_id"]] * len(X)
        sums.append(dict(event_id=meta["event_id"], label=meta["label"],
                         group=meta.get("group"), windows=len(X)))
    if not Xs:
        return None, None, None, sums
    return np.concatenate(Xs), np.array(ys), np.array(gs), sums


def _logreg(seed=0):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(max_iter=3000, class_weight="balanced",
                              random_state=seed)


def _grouped_cv(X, y, groups, n_splits=3, seed=0):
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.preprocessing import StandardScaler
    uniq = np.unique(groups)
    n_splits = max(2, min(n_splits, len(uniq)))
    kf = GroupKFold(n_splits=n_splits)
    scores, per_class = [], {}
    for tr, te in kf.split(X, y, groups):
        sc = StandardScaler().fit(X[tr])
        m = _logreg(seed).fit(sc.transform(X[tr]), y[tr])
        pr = m.predict(sc.transform(X[te]))
        scores.append(balanced_accuracy_score(y[te], pr))
        for c in np.unique(y[te]):
            per_class.setdefault(c, []).append(float((pr[y[te] == c] == c).mean()))
    return dict(balanced_acc=float(np.mean(scores)),
                balanced_acc_std=float(np.std(scores)),
                per_class={c: float(np.mean(v)) for c, v in per_class.items()},
                n_splits=n_splits)


def train_candidate(bundle_dir, meta_path, dataset_path, events_dir, note=None):
    """Build + evaluate a candidate clsN head. Returns the candidate report
    (also persisted under models/activity-candidates/). Never touches test."""
    model = ActivityModel.load(bundle_dir)
    base = _train_cache(bundle_dir, meta_path, dataset_path)
    Xe, ye, ge, sums = load_labeled_events(model, events_dir)
    report = dict(schema="phantom-activity-candidate-v1",
                  created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  note=note, view="csi", head="clsN",
                  limitation=("CSI-view only: unknown events persist CSI context, "
                              "not radar/aux. A fused candidate would require "
                              "inventing sensor data."),
                  events=sums)
    if Xe is None:
        report.update(status="rejected", reason="no labeled events with usable windows")
        return _register(report)
    new_labels = sorted(set(ye) - set(base["y"]))
    per_new = {c: int((ye == c).sum()) for c in new_labels}
    if not new_labels:
        report.update(status="rejected",
                      reason="all labeled events use existing classes; nothing new to learn")
        return _register(report)
    too_small = {c: n for c, n in per_new.items() if n < MIN_EVENT_WINDOWS}
    if too_small:
        report.update(status="rejected",
                      reason=(f"new classes below MIN_EVENT_WINDOWS={MIN_EVENT_WINDOWS}: "
                              f"{too_small}. Record more or longer events."))
        return _register(report)

    X = np.concatenate([base["X"], Xe])
    y = np.concatenate([base["y"], ye])
    groups = np.concatenate([base["groups"], ge])
    cv = _grouped_cv(X, y, groups)
    orig_mask = np.isin(groups, base["groups"])
    cv_orig = _grouped_cv(X[orig_mask], y[orig_mask], groups[orig_mask])
    archived = (model.b.get("cv") or model.b.get("checkpoint_cv") or {}).get("csi:cls3", {})
    archived_acc = archived.get("balanced_acc")
    # Fail-closed: without the archived reference the gate cannot be verified.
    nonreg = (archived_acc is not None
              and cv_orig["balanced_acc"] >= archived_acc - NONREGRESSION_TOLERANCE)
    report.update(status="candidate",
                  new_classes=new_labels, per_new_windows=per_new,
                  cv=cv, cv_original_classes=cv_orig,
                  archived_csi_cls3=archived_acc,
                  nonregression=dict(passed=bool(nonreg),
                                     tolerance=NONREGRESSION_TOLERANCE,
                                     detail=(f"candidate original-class CV "
                                             f"{cv_orig['balanced_acc']:.4f} vs archived "
                                             f"{archived_acc} - {NONREGRESSION_TOLERANCE}")),
                  n_windows=int(len(X)), n_event_windows=int(len(Xe)))
    if not nonreg:
        report["status"] = "rejected"
        report["reason"] = "non-regression gate failed"
        return _register(report)

    # fit the actual candidate head on all rows (train split + events)
    from sklearn.preprocessing import StandardScaler
    import joblib
    scaler = StandardScaler().fit(X)
    head = _logreg(0).fit(scaler.transform(X), y)
    cid = time.strftime("cand-%Y%m%dT%H%M%SZ", time.gmtime())
    cdir = os.path.join(CANDIDATE_ROOT, cid)
    os.makedirs(cdir, exist_ok=True)
    joblib.dump(dict(scaler=scaler, head=head, classes=list(head.classes_),
                     pca_mu=base["pca_mu"], pca_v=base["pca_v"]),
                os.path.join(cdir, "candidate.joblib"))
    report["candidate_id"] = cid
    report["artifact"] = os.path.join(cdir, "candidate.joblib")
    return _register(report, cdir)


def _register(report, cdir=None):
    os.makedirs(CANDIDATE_ROOT, exist_ok=True)
    if cdir:
        with open(os.path.join(cdir, "report.json"), "w") as fh:
            json.dump(report, fh, indent=1)
    reg = []
    if os.path.exists(REGISTRY):
        reg = json.load(open(REGISTRY))
    reg = [r for r in reg if r.get("candidate_id") != report.get("candidate_id")]
    reg.append({k: report.get(k) for k in
                ("candidate_id", "created_utc", "status", "reason", "new_classes",
                 "cv", "cv_original_classes", "nonregression", "note")})
    with open(REGISTRY, "w") as fh:
        json.dump(reg, fh, indent=1)
    return report


def list_candidates():
    if not os.path.exists(REGISTRY):
        return []
    return json.load(open(REGISTRY))


def decide_candidate(candidate_id, decision):
    reg = list_candidates()
    for r in reg:
        if r.get("candidate_id") == candidate_id:
            if r.get("status") != "candidate":
                raise ValueError(f"candidate is {r.get('status')}; only 'candidate' can be decided")
            r["status"] = "approved" if decision == "approve" else "rejected"
            r["decided_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            with open(REGISTRY, "w") as fh:
                json.dump(reg, fh, indent=1)
            return r
    raise ValueError("unknown candidate_id")
