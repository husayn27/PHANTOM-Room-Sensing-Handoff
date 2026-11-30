"""CSI-only capability and model study (run-03) on existing labeled data.

Reuses the run-02 data path (phantom_wifi_benchmark.dataset, whole-block folds, identical
test windows) and adds window-level CSI feature groups, gradient boosting, cluster
bootstrap uncertainty, a pre-registered promotion rule and an external cross-firmware
test on the Nov-18 cohort. Read-only: no deployed model is modified or replaced.

Within-session caveat: Phase 7 is one visit, one room, one participant, fixed placement.
The Nov-18 cohort is the same room and participant but older auto-scale CSI firmware; it
is used only as an external test set and never pooled into training.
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

SEED = 1729
CLASSES = ("EMPTY", "STATIONARY", "WALKING")
NOV18_LABELS = dict(EMPTY="EMPTY", PERSON_STANDING="STATIONARY", PERSON_WALKING="WALKING")
WINDOW_NS = 4_000_000_000
HOP_NS = 1_000_000_000
FS = 5.0
GRID = np.arange(-3.8, .01, .2)
NBANDS = 8
BANDS_HZ = ((.25, .5), (.5, 1.), (1., 1.5), (1.5, 2.5))
# Absolute amplitude/RSSI levels are kept out of the main set: phase 8 found their static-person
# effect reverses between blocks, and the Nov-18 firmware rescales amplitude.
MAIN_GROUPS = ("amp", "norm", "var", "corr", "fft", "pca", "bg", "phase")
ABLATION_GROUPS = MAIN_GROUPS+("levels",)
NEURAL = ("cnn1d", "cnn2d", "tcn", "gru")
BASELINE = "rf_deployed"
REFERENCE_MODELS = ("rf_deployed", "rf_existing_retrained", "logistic_existing")
CANDIDATES = ("logistic_new", "hgb_new", "rf_new")+NEURAL
BOOT_REPS = 5000
EPOCHS = 60
# Fixed before any run-03 result was computed.
PROMOTION_RULE = dict(
    baseline=BASELINE, candidates=list(CANDIDATES), min_macro_f1_gain=.05,
    paired_cluster_bootstrap_ci=.95, ci_must_exclude_zero=True, gain_positive_in_every_fold=True,
    external_macro_f1_not_below_baseline=True,
    external_basis="Unadapted external Nov-18 macro F1 of the candidate trained on all P7 trials vs the deployed final RF",
    action="Report only. Nothing is replaced regardless of verdict.")


# ----------------------------------------------------------------------------- data

class Stream:
    """CSI packets of one recording as arrays; amplitude is checked against the decoded spectrum."""

    def __init__(self, points):
        import phantom_wifi_raw as R
        from phantom_hardware import CSI_HEADER
        keep = [p for p in points if p["values"] is not None]
        self.host = np.array([p["host_ns"] for p in keep], dtype=np.int64)
        self.amp = np.array([p["values"]["spectrum"] for p in keep], dtype=float).reshape(-1, 56)
        self.rssi = np.array([p["values"]["rssi"] for p in keep], dtype=float)
        z = []
        for p in keep:
            if "iq" in p:
                z.append(p["iq"])
            else:
                fields = next(csv.reader([bytes.fromhex(p["raw_hex"]).decode().strip()]))
                z.append(R.complex_csi(dict(zip(CSI_HEADER, fields))))
        self.z = np.array(z, dtype=complex).reshape(-1, 56)
        if len(keep) and np.max(np.abs(np.abs(self.z)-self.amp)) > 1e-9:
            raise ValueError("Raw I/Q does not reproduce the decoded amplitude spectrum")

    def window(self, end_ns, span_ns=WINDOW_NS):
        lo, hi = np.searchsorted(self.host, end_ns-span_ns, "right"), np.searchsorted(self.host, end_ns, "right")
        return dict(t=(self.host[lo:hi]-end_ns)/1e9, amp=self.amp[lo:hi], rssi=self.rssi[lo:hi], z=self.z[lo:hi])


def load_nov18(dataset_dir, root):
    """Nov-18 S01 cohort: raw CSV rows joined to verified host timing (csi_dataset.load_packets)."""
    import phantom_wifi_raw as R
    from csi_collect import usable
    from csi_dataset import load_packets, load_sessions, verify_raw
    meta = load_sessions(dataset_dir)["S01"]
    records = [r for r in meta["recordings"] if usable(r)]
    dirs = {r["recording_dir"] for r in records}
    if len(dirs) != 1:
        raise ValueError("Expected one Nov-18 recording directory")
    folder = Path(root)/dirs.pop()
    packets = load_packets(folder)
    rows = []
    with (folder/"packets.csv").open(newline="") as f:
        header = None
        for values in csv.reader(f):
            if values and values[0] == "type":
                header = values
            elif values and values[0] == "CSI_DATA":
                rows.append(dict(zip(header, values)))
    if len(rows) != len(packets):
        raise ValueError("packets.csv and timing disagree")
    points = []
    for p, row in zip(packets, rows):
        if int(row["id"]) != p["id"] or int(row["local_timestamp"]) != p["device_us"]:
            raise ValueError("Raw row/timing mismatch")
        points.append(dict(host_ns=int(round(p["t"]*1e9)), epoch=0, sequence=p["id"], iq=R.complex_csi(row),
                           values=dict(spectrum=p["spectrum"], rssi=p["rssi"], channel=p["channel"])))
    segments = [dict(recording_id=r["recording_id"], label=NOV18_LABELS[r["label"]], source_label=r["label"],
                     start_ns=int(round(r["usable_start_t"]*1e9)), end_ns=int(round(r["usable_end_t"]*1e9)),
                     position=r.get("position"), speed=r.get("speed")) for r in records]
    return dict(points=points, segments=segments, source=str(folder.resolve()), raw_check=verify_raw(folder),
                session_id="S01", packets=len(points))


# ------------------------------------------------------------------------- features

def banded(v):
    return np.asarray(v, dtype=float).reshape(NBANDS, -1).mean(-1)


def interp_grid(t, x):
    return np.stack([np.interp(GRID, t, x[:, j]) for j in range(x.shape[1])], 1)


def band_energy(g):
    """Hann-windowed power of centered (time, channels) series in BANDS_HZ, plus total non-DC power."""
    g = g-g.mean(0)
    spec = np.abs(np.fft.rfft(g*np.hanning(len(g))[:, None], axis=0))**2
    f = np.fft.rfftfreq(len(g), 1/FS)
    bands = np.array([spec[(f >= lo) & ((f < hi) if hi < FS/2 else (f <= hi))].sum(0) for lo, hi in BANDS_HZ])
    return bands, spec[f > 0].sum(0)


def sanitize_phase(z):
    """Unwrap across subcarriers, remove per-packet linear slope and offset (phantom_wifi_raw.sanitize)."""
    import phantom_wifi_raw as R
    return R.sanitize(np.atleast_2d(z))


def circular_std(phase, axis=0):
    r = np.abs(np.exp(1j*phase).mean(axis))
    return np.sqrt(-2*np.log(np.clip(r, 1e-12, 1.)))


def motion_index(n):
    """The deployed definition: 1 - mean correlation between consecutive gain-normalized packets."""
    c = n-n.mean(1, keepdims=True)
    norms = np.linalg.norm(c, axis=1)
    return float(1-((c[1:]*c[:-1]).sum(1)/np.maximum(norms[1:]*norms[:-1], 1e-12)).mean())


def base_features(w):
    """Fold-independent window features. Returns (groups, aux) where aux feeds fold-fitted transforms."""
    a, t, rssi = w["amp"], w["t"], w["rssi"]
    gain = a.mean(1)
    n = a/np.maximum(gain[:, None], 1e-6)
    cv = a.std(0)/np.maximum(a.mean(0), 1e-6)
    sd, md = n.std(0), np.abs(np.diff(n, axis=0)).mean(0)
    g = interp_grid(t, n)
    gc = g-g.mean(0)
    s = gc.std(0)
    ok = s > 1e-9
    corr = np.eye(56)
    if ok.sum() >= 2:
        sub = (gc[:, ok].T@gc[:, ok])/(len(gc)*np.outer(s[ok], s[ok]))
        corr[np.ix_(ok, ok)] = sub
    off = corr[~np.eye(56, dtype=bool)]
    eig = np.linalg.eigvalsh(corr)
    lag1 = float(((gc[1:]*gc[:-1]).sum(0)[ok]/np.maximum((gc**2).sum(0)[ok], 1e-12)).mean()) if ok.any() else 0.
    energy, total = band_energy(g)
    e = energy.mean(1)
    ps = sanitize_phase(w["z"])
    cs = circular_std(ps, 0)
    dphi = np.angle(np.exp(1j*np.diff(ps, axis=0)))
    groups = dict(
        levels=np.array([np.log10(max(gain.mean(), 1e-6)), rssi.mean()]),
        amp=np.array([gain.std()/max(gain.mean(), 1e-6), cv.mean(), cv.max(), np.median(cv),
                      rssi.std(), np.abs(np.diff(rssi)).mean()]),
        norm=banded(n.mean(0)),
        var=np.concatenate([banded(sd), [sd.mean(), sd.max(), md.mean()]]),
        corr=np.array([off.mean(), np.abs(off).mean(), np.diag(corr, 1).mean(), (np.abs(off) > .5).mean(),
                       eig[-1]/max(eig.sum(), 1e-9), motion_index(n), lag1]),
        fft=np.concatenate([np.log10(e+1e-12), e/max(total.mean(), 1e-12)]),
        phase=np.concatenate([banded(cs), [cs.mean(), np.median(cs), np.abs(dphi).mean()]]))
    aux = dict(g=g, shape_db=20*np.log10(np.maximum(n.mean(0), 1e-6)), sd=sd)
    return groups, aux


class FoldTransform:
    """PCA basis and EMPTY background reference, estimated from training-fold windows only."""

    def fit(self, aux, labels):
        from sklearn.decomposition import PCA
        labels = np.asarray(labels)
        self.pca = PCA(3, random_state=SEED).fit(np.concatenate([a["g"]-a["g"].mean(0) for a in aux]))
        empty = [a for a, y in zip(aux, labels) if y == 0]
        if not empty:
            raise ValueError("Background reference needs training EMPTY windows")
        self.ref_shape = np.median([a["shape_db"] for a in empty], 0)
        self.ref_sd = np.median([a["sd"] for a in empty], 0)
        self.n_reference_windows = len(empty)
        return self

    def transform(self, a):
        gc = a["g"]-a["g"].mean(0)
        proj = gc@self.pca.components_.T
        v = proj.var(0)
        energy, total = band_energy(proj)
        d = a["shape_db"]-self.ref_shape
        d = d-np.median(d)
        r = np.log((a["sd"]+1e-6)/(self.ref_sd+1e-6))
        return dict(pca=np.concatenate([np.log10(v+1e-12), [v.sum()/max(gc.var(0).sum(), 1e-12)],
                                        energy[1:].sum(0)/np.maximum(total, 1e-12)]),
                    bg=np.concatenate([[np.sqrt((d**2).mean()), np.abs(d).max()], banded(np.abs(d)), [r.mean(), r.max()]]))


def doppler_log(base):
    """log10 of mean amplitude power in 0.5-2.5 Hz (fft group entries 1-3 are log10 band powers)."""
    return float(np.log10((10**base["fft"][1:4]).sum()))


def vector(row, fold, groups):
    parts = {**row["base"], **fold}
    return np.concatenate([parts[g] for g in groups])


# --------------------------------------------------------------------------- models

def feature_model(kind):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "logistic_existing":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=1000, random_state=SEED))
    if kind == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=5000, random_state=SEED))
    if kind == "rf":
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced",
                                      random_state=SEED, n_jobs=1)
    if kind == "hgb":
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=10,
                                              l2_regularization=1., class_weight="balanced", early_stopping=False,
                                              random_state=SEED)
    raise ValueError(kind)


def train_neural(family, x, y):
    import torch
    import phantom_wifi_benchmark as B
    model = B.neural(family)
    optim = torch.optim.Adam(model.parameters(), lr=.003)
    tx, target = torch.tensor(x), torch.tensor(y)
    for _ in range(EPOCHS):
        model.train()
        optim.zero_grad()
        torch.nn.functional.cross_entropy(model(tx), target).backward()
        optim.step()
    model.eval()
    return model


def neural_proba(model, x):
    import torch
    with torch.inference_mode():
        return torch.softmax(model(torch.tensor(x)), 1).numpy()


def tensor_norm(x):
    return x.mean((0, 2), keepdims=True), np.maximum(x.std((0, 2), keepdims=True), 1e-3)


def apply_norm(x, stats):
    return np.clip((x-stats[0])/stats[1], -10, 10).astype(np.float32)


def robust_stats(x):
    q75, q25 = np.percentile(x, [75, 25], axis=0)
    iqr = q75-q25
    return np.median(x, 0), np.where(iqr > 1e-9, iqr, 1.)


def time_single(predict, samples, n=20):
    out = []
    for s in samples[:n]:
        began = time.perf_counter()
        predict(s[None])
        out.append((time.perf_counter()-began)*1000)
    return out


# -------------------------------------------------------------------------- metrics

def fast_macro_f1(y, pred):
    cm = np.bincount(np.asarray(y)*3+np.asarray(pred), minlength=9).reshape(3, 3)
    denom = cm.sum(0)+cm.sum(1)
    return float(np.mean(np.where(denom > 0, 2*np.diag(cm)/np.maximum(denom, 1), 0.)))


def metrics(y, p):
    import phantom_wifi_benchmark as B
    y = np.asarray(y)
    m = B.metrics(y, p)
    occ = (1-p[:, 0]) >= .5
    empty = y == 0
    m.update(occupancy_fpr=float(occ[empty].mean()) if empty.any() else None,
             occupancy_false_empty_rate=float((~occ[~empty]).mean()) if (~empty).any() else None,
             occupancy_rule="occupied if P(EMPTY) <= 0.5")
    if abs(m["macro_f1"]-fast_macro_f1(y, p.argmax(1))) > 1e-12:
        raise AssertionError("Macro F1 implementations disagree")
    return m


def cluster_bootstrap(y, clusters, preds, reps=BOOT_REPS, seed=SEED):
    """Resample whole trials with replacement, stratified by class (every trial has one class)."""
    y, clusters = np.asarray(y), np.asarray(clusters)
    uniq = sorted(set(clusters.tolist()))
    idx = {c: np.flatnonzero(clusters == c) for c in uniq}
    label = {c: int(y[idx[c][0]]) for c in uniq}
    if any(len(set(y[idx[c]].tolist())) != 1 for c in uniq):
        raise ValueError("Cluster spans several classes")
    strata = [[c for c in uniq if label[c] == k] for k in range(3)]
    rng = np.random.default_rng(seed)
    out = {k: np.empty(reps) for k in preds}
    for r in range(reps):
        chosen = [s[i] for s in strata if s for i in rng.integers(0, len(s), len(s))]
        sel = np.concatenate([idx[c] for c in chosen])
        for k, pr in preds.items():
            out[k][r] = fast_macro_f1(y[sel], np.asarray(pr)[sel])
    return out


def ci(values, level=.95):
    lo, hi = np.quantile(values, [(1-level)/2, 1-(1-level)/2])
    return [float(lo), float(hi)]


def spearman(x, y):
    from scipy.stats import spearmanr
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(spearmanr(x, y).statistic)


# ------------------------------------------------------------------------- windows

def csi_window_row(points, stream, end, need_tensor=True):
    import phantom_adaptive as A
    import phantom_wifi_benchmark as B
    x = B.tensor(points, end)
    f, info = A.csi_features(A.clean(points, end), end, "dynamic")
    if f is None or (need_tensor and x is None):
        return None
    base, aux = base_features(stream.window(end))
    return dict(end_ns=end, x=x, existing=f, base=base, aux=aux, motion=info["motion"])


def session_rows(points, stream, start_ns, end_ns):
    """Every valid window of a recording span at 1 s hop, without labels (unsupervised normalization)."""
    out = []
    for end in range(start_ns+WINDOW_NS, end_ns+1, HOP_NS):
        r = csi_window_row(points, stream, end)
        if r is not None:
            out.append(r)
    return out


# --------------------------------------------------------------------------- study

def run(recordings, deployment, dataset_dir, root, out, reps=BOOT_REPS):
    import torch
    import phantom_adaptive as A
    import phantom_five_prelim as P7
    import phantom_wifi_benchmark as B
    from phantom_recording import sha
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    started = time.time()

    trials, excluded = P7.catalog(recordings)
    by_id = {t["recording_id"]: t for t in trials}
    streams = {t["recording_id"]: Stream(t["points"]["csi1"]) for t in trials}
    rows = B.dataset(trials)
    for r in rows:
        r["base"], r["aux"] = base_features(streams[r["trial"]].window(r["end_ns"]))
        r["motion"] = A.csi_features(A.clean(by_id[r["trial"]]["points"]["csi1"], r["end_ns"]), r["end_ns"])[1]["motion"]
        for sid in A.RADARS:
            info = A.radar_features(A.clean(by_id[r["trial"]]["points"][sid], r["end_ns"]), r["end_ns"])[1]
            r[sid+"_moving_energy"] = info.get("moving_energy")
    blocks = sorted({r["block"] for r in rows})
    print("P7 rows", len(rows), "eval", sum(r["eval"] for r in rows), flush=True)

    feature_sets = dict(logistic_new=("logistic", MAIN_GROUPS), hgb_new=("hgb", MAIN_GROUPS), rf_new=("rf", MAIN_GROUPS))
    ablations = {f"rf_only_{g}": ("rf", (g,)) for g in ABLATION_GROUPS}
    ablations["rf_main_plus_levels"] = ("rf", MAIN_GROUPS+("levels",))
    ablations["rf_main_without_phase"] = ("rf", tuple(g for g in MAIN_GROUPS if g != "phase"))
    all_models = list(REFERENCE_MODELS)+list(CANDIDATES)+list(ablations)
    cv = {m: dict(p=[], latency=[]) for m in all_models}
    test_meta, splits, fold_f1 = [], [], {m: {} for m in all_models}
    feature_latency = []
    for held in blocks:
        train, test = B.partition(rows, held)
        engine, _ = A.load_engine(deployment, f"holdout-B{held:02d}")
        if {r["trial"] for r in test} & set(engine.info.get("training_trials", [])):
            raise ValueError("Deployed expert saw a held-out trial")
        splits.append(dict(held=held, train_trials=sorted({r["trial"] for r in train}),
                           test_trials=sorted({r["trial"] for r in test}), train_windows=len(train), test_windows=len(test)))
        y = np.array([r["label"] for r in train])
        yt = np.array([r["label"] for r in test])
        fold = FoldTransform().fit([r["aux"] for r in train], y)
        ftr = [fold.transform(r["aux"]) for r in train]
        fte = [fold.transform(r["aux"]) for r in test]
        for r in test[:20]:
            began = time.perf_counter()
            g, aux = base_features(streams[r["trial"]].window(r["end_ns"]))
            fold.transform(aux)
            feature_latency.append((time.perf_counter()-began)*1000)
        xe, xte = np.stack([r["f"]["csi1"] for r in train]), np.stack([r["f"]["csi1"] for r in test])
        probs, lat = {}, {}
        m = engine.models["csi1"]
        probs["rf_deployed"], lat["rf_deployed"] = m.predict_proba(xte), time_single(m.predict_proba, xte)
        m = A.train_expert(xe, [CLASSES[v] for v in y])
        probs["rf_existing_retrained"], lat["rf_existing_retrained"] = m.predict_proba(xte), time_single(m.predict_proba, xte)
        m = feature_model("logistic_existing").fit(xe, y)
        probs["logistic_existing"], lat["logistic_existing"] = m.predict_proba(xte), time_single(m.predict_proba, xte)
        for name, (kind, groups) in {**feature_sets, **ablations}.items():
            X = np.stack([vector(r, f, groups) for r, f in zip(train, ftr)])
            Xt = np.stack([vector(r, f, groups) for r, f in zip(test, fte)])
            m = feature_model(kind).fit(X, y)
            probs[name], lat[name] = m.predict_proba(Xt), time_single(m.predict_proba, Xt)
        stats = tensor_norm(np.stack([r["x"] for r in train]))
        x, xt = apply_norm(np.stack([r["x"] for r in train]), stats), apply_norm(np.stack([r["x"] for r in test]), stats)
        for fam in NEURAL:
            m = train_neural(fam, x, y)
            probs[fam] = neural_proba(m, xt)
            with torch.inference_mode():
                lat[fam] = time_single(lambda s: m(torch.tensor(s)), xt)
        for name in all_models:
            cv[name]["p"].append(probs[name])
            cv[name]["latency"] += lat[name]
            fold_f1[name][held] = fast_macro_f1(yt, probs[name].argmax(1))
        test_meta += [dict(trial=r["trial"], block=held, end_ns=r["end_ns"], label=r["label"]) for r in test]
        print("held", held, {k: round(fold_f1[k][held], 3) for k in REFERENCE_MODELS+CANDIDATES}, flush=True)
    yt = np.array([r["label"] for r in test_meta])
    clusters = np.array([r["trial"] for r in test_meta])
    for name in all_models:
        cv[name]["p"] = np.concatenate(cv[name]["p"])

    # ------------------------------------------------------------ external Nov-18 test
    ext = load_nov18(dataset_dir, root)
    nov_points = ext["points"]
    nov_stream = Stream(nov_points)
    ext_rows = []
    for seg in ext["segments"]:
        for end in range(seg["start_ns"]+WINDOW_NS, seg["end_ns"]+1, 4*HOP_NS):
            r = csi_window_row(nov_points, nov_stream, end)
            if r is not None:
                ext_rows.append(dict(r, trial=seg["recording_id"], label=CLASSES.index(seg["label"])))
    print("Nov-18 eval windows", len(ext_rows), flush=True)
    full_train = rows
    y_all = np.array([r["label"] for r in full_train])
    full_fold = FoldTransform().fit([r["aux"] for r in full_train], y_all)
    for r in full_train+ext_rows:
        r["fold_all"] = full_fold.transform(r["aux"])
    # Unsupervised per-session statistics: every valid window of each whole recording, labels unused.
    p7_session = []
    for t in trials:
        p7_session += session_rows(t["points"]["csi1"], streams[t["recording_id"]], t["start_ns"], t["end_ns"])
    nov_session = session_rows(nov_points, nov_stream, int(nov_stream.host[0]), int(nov_stream.host[-1]))
    for r in p7_session+nov_session:
        r["fold_all"] = full_fold.transform(r["aux"])
    yx = np.array([r["label"] for r in ext_rows])
    xclusters = np.array([r["trial"] for r in ext_rows])
    final_engine, _ = A.load_engine(deployment, "final")
    external = {}

    def feats(rs, groups):
        return np.stack([vector(r, r["fold_all"], groups) for r in rs])

    def existing(rs):
        return np.stack([r["f"]["csi1"] if "f" in r else r["existing"] for r in rs])

    norm = {}
    for variant in ("unadapted", "session_robust"):
        def scale(train_x, test_x, train_sess, test_sess):
            if variant == "unadapted":
                return train_x, test_x
            a, b = robust_stats(train_sess), robust_stats(test_sess)
            return (train_x-a[0])/a[1], (test_x-b[0])/b[1]
        probs = {}
        if variant == "unadapted":
            probs["rf_deployed"] = final_engine.models["csi1"].predict_proba(existing(ext_rows))
        xe, xte = scale(existing(full_train), existing(ext_rows), existing(p7_session), existing(nov_session))
        probs["rf_existing_retrained"] = A.train_expert(xe, [CLASSES[v] for v in y_all]).predict_proba(xte)
        probs["logistic_existing"] = feature_model("logistic_existing").fit(xe, y_all).predict_proba(xte)
        for name, (kind, groups) in {**feature_sets, **ablations}.items():
            X, Xt = scale(feats(full_train, groups), feats(ext_rows, groups), feats(p7_session, groups), feats(nov_session, groups))
            probs[name] = feature_model(kind).fit(X, y_all).predict_proba(Xt)
        xs, xts = np.stack([r["x"] for r in full_train]), np.stack([r["x"] for r in ext_rows])
        if variant == "unadapted":
            st = tensor_norm(xs)
            x, xt = apply_norm(xs, st), apply_norm(xts, st)
        else:
            x = apply_norm(xs, tensor_norm(np.stack([r["x"] for r in p7_session])))
            xt = apply_norm(xts, tensor_norm(np.stack([r["x"] for r in nov_session])))
        for fam in NEURAL:
            probs[fam] = neural_proba(train_neural(fam, x, y_all), xt)
        external[variant] = probs
        norm[variant] = ("none: training statistics only" if variant == "unadapted" else
                         "feature median/IQR (tensor per-subcarrier mean/std for neural nets) from every valid 1 s-hop "
                         "window of the whole session; labels unused")

    shift = cohort_shift(full_train, ext_rows, p7_session, nov_session)

    # --------------------------------------------------------------- uncertainty
    cv_pred = {k: cv[k]["p"].argmax(1) for k in all_models}
    boot = cluster_bootstrap(yt, clusters, cv_pred, reps)
    ext_boot = {v: cluster_bootstrap(yx, xclusters, {k: p.argmax(1) for k, p in external[v].items()}, reps, SEED+1)
                for v in external}
    report = dict(
        schema="phantom-wifi-study-v1", status="EXPLORATORY_WITHIN_SESSION_PLUS_EXTERNAL_SMALL_COHORT",
        caveat=("P7: one visit, one room, one participant, fixed placement; 54 test windows from 9 trials. Nov-18: same room "
                "and participant, older auto-scale firmware, 15 segments. Cluster bootstrap with 3 (P7) or 5 (Nov-18) trials "
                "per class is coarse and understates between-session uncertainty. No deployment change."),
        promotion_rule=PROMOTION_RULE, seed=SEED, bootstrap_reps=reps,
        bootstrap="Stratified cluster bootstrap: resample whole test trials with replacement within each class",
        python=platform.python_version(), torch=torch.__version__, torch_threads=torch.get_num_threads(),
        code_sha256=sha(Path(__file__)), splits=splits, excluded_trials=excluded,
        provenance=[dict(trial=t["recording_id"], manifest_sha256=t["manifest_sha256"]) for t in trials],
        feature_groups=dict(
            levels="log10 mean amplitude, mean RSSI (absolute levels; ablation only, excluded from main set)",
            amp="temporal CV of per-packet gain, mean/max/median temporal CV of raw subcarrier amplitude, RSSI std and mean |diff|",
            norm="gain-normalized mean amplitude shape, 8 subcarrier bands",
            var="temporal std of gain-normalized amplitude (8 bands, mean, max) and mean |packet diff|",
            corr="56x56 subcarrier correlation over the 5 Hz grid: mean, mean |r|, adjacent mean, fraction |r|>0.5, top-eigenvalue share; deployed motion index; lag-1 autocorrelation",
            fft="Hann-windowed amplitude power in 0.25-0.5, 0.5-1, 1-1.5, 1.5-2.5 Hz (log mean and fraction of non-DC power)",
            pca="PCA(3) fit on training-fold grids: log variance per PC, window variance share, 0.5-2.5 Hz energy fraction per PC",
            bg="vs median EMPTY reference from training-fold EMPTY windows: level-removed shape deviation (RMS, max, 8 bands), log temporal-std ratio (mean, max)",
            phase="raw I/Q: unwrap across subcarriers, remove per-packet linear slope+offset, circular temporal std (8 bands, mean, median), mean |packet phase diff|"),
        phase_access=dict(available=True, source="P7 raw_hex CSI lines in events.jsonl; Nov-18 packets.csv",
                          check="|I+jQ| equals the decoded amplitude spectrum for every packet (max error <= 1e-9)"),
        cv={}, external=dict(source=ext["source"], session_id=ext["session_id"], packets=ext["packets"],
                             raw_serial_check=ext["raw_check"], segments=ext["segments"], windows=len(ext_rows),
                             windows_per_class={c: int((yx == i).sum()) for i, c in enumerate(CLASSES)},
                             normalization=norm, cohort_note="Older auto-scale CSI firmware; never used for training",
                             session_normalization_windows=dict(p7=len(p7_session), nov18=len(nov_session)),
                             cohort_shift=shift, variants={}),
        latency=dict(feature_extraction_new_median_ms=float(np.median(feature_latency)),
                     feature_extraction_new_p95_ms=float(np.quantile(feature_latency, .95)),
                     scope="Model latency: single-window predict on precomputed input (20 windows per fold). Feature "
                           "latency: new base features + fold transforms from the packet arrays."))
    for name in all_models:
        m = metrics(yt, cv[name]["p"])
        m.update(macro_f1_ci95=ci(boot[name]), fold_macro_f1={f"B{k:02d}": v for k, v in fold_f1[name].items()},
                 inference_median_ms=float(np.median(cv[name]["latency"])),
                 inference_p95_ms=float(np.quantile(cv[name]["latency"], .95)),
                 role="baseline" if name == BASELINE else "reference" if name in REFERENCE_MODELS else
                 "candidate" if name in CANDIDATES else "ablation (not eligible)")
        if name != BASELINE:
            diff = boot[name]-boot[BASELINE]
            m["paired_vs_baseline"] = dict(
                macro_f1_gain=m["macro_f1"]-fast_macro_f1(yt, cv_pred[BASELINE]), gain_ci95=ci(diff),
                prob_gain_positive=float((diff > 0).mean()),
                fold_gain={f"B{k:02d}": fold_f1[name][k]-fold_f1[BASELINE][k] for k in blocks})
        report["cv"][name] = m
    for variant, probs in external.items():
        report["external"]["variants"][variant] = {}
        for name, p in probs.items():
            m = metrics(yx, p)
            m["macro_f1_ci95"] = ci(ext_boot[variant][name])
            if variant == "unadapted" and name != BASELINE:
                d = ext_boot[variant][name]-ext_boot[variant][BASELINE]
                m["paired_vs_baseline"] = dict(macro_f1_gain=m["macro_f1"]-fast_macro_f1(yx, probs[BASELINE].argmax(1)),
                                               gain_ci95=ci(d))
            report["external"]["variants"][variant][name] = m

    # ----------------------------------------------------------- reproduction check
    run02 = Path(__file__).resolve().parent/"experiments/wifi-research/20261129-run-02"
    report["reproduction"] = reproduction(report, run02, test_meta, cv)

    # ---------------------------------------------------------------- promotion
    verdict = []
    ext_base = report["external"]["variants"]["unadapted"][BASELINE]["macro_f1"]
    for name in CANDIDATES:
        c = report["cv"][name]["paired_vs_baseline"]
        e = report["external"]["variants"]["unadapted"][name]["macro_f1"]
        checks = dict(gain_ge_0_05=c["macro_f1_gain"] >= PROMOTION_RULE["min_macro_f1_gain"],
                      ci_excludes_zero=c["gain_ci95"][0] > 0,
                      positive_every_fold=all(v > 0 for v in c["fold_gain"].values()),
                      external_not_worse=e >= ext_base)
        verdict.append(dict(model=name, cv_gain=c["macro_f1_gain"], gain_ci95=c["gain_ci95"], fold_gain=c["fold_gain"],
                            external_macro_f1=e, external_baseline_macro_f1=ext_base, checks=checks, passes=all(checks.values())))
    passing = [v for v in verdict if v["passes"]]
    report["promotion"] = dict(per_candidate=verdict,
                               verdict=("KEEP_DEPLOYED_RF" if not passing else
                                        "RULE_MET_BY: "+", ".join(v["model"] for v in passing)+" (report only; nothing replaced)"),
                               multiplicity_note=f"{len(CANDIDATES)} candidates tested without multiplicity correction")

    # ------------------------------------------------------------- capabilities
    report["capabilities"] = capabilities(trials, streams, rows, full_fold, final_engine, full_train, y_all, out)
    report["capabilities"]["multi_person"] = dict(status="NOT_MEASURED", reason="No labeled multi-person CSI data (TWO_PEOPLE deferred)")
    report["runtime_s"] = time.time()-started

    preds = []
    for i, r in enumerate(test_meta):
        preds.append(dict(split="cv", trial=r["trial"], block=r["block"], end_ns=r["end_ns"], truth=CLASSES[r["label"]],
                          p={k: [round(float(v), 6) for v in cv[k]["p"][i]] for k in all_models}))
    for i, r in enumerate(ext_rows):
        preds.append(dict(split="external_nov18", trial=r["trial"], end_ns=r["end_ns"], truth=CLASSES[r["label"]],
                          p={f"{v}:{k}": [round(float(q), 6) for q in p[i]] for v, ps in external.items() for k, p in ps.items()}))
    (out/"predictions.jsonl").write_text("".join(json.dumps(p)+"\n" for p in preds))
    (out/"results.json").write_text(json.dumps(report, indent=2, default=float)+"\n")
    plots(report, boot, out)
    (out/"REPORT.md").write_text(render(report))
    print("verdict", report["promotion"]["verdict"], "runtime", round(report["runtime_s"], 1), "s", flush=True)
    return report


SHIFT_SCALARS = dict(
    motion_index=lambda r: r["motion"], gain_normalized_std_mean=lambda r: r["base"]["var"][8],
    doppler_log_0p5_2p5hz=lambda r: doppler_log(r["base"]), phase_circular_std_mean=lambda r: r["base"]["phase"][8],
    gain_temporal_cv=lambda r: r["base"]["amp"][0], log10_mean_amplitude=lambda r: r["base"]["levels"][0],
    rssi_mean_dbm=lambda r: r["base"]["levels"][1])


def cohort_shift(p7_rows, ext_rows, p7_session, nov_session):
    """Per-class medians of interpretable scalars in each cohort (diagnostic for the external result)."""
    out = {}
    for name, fn in SHIFT_SCALARS.items():
        out[name] = dict(
            p7={c: float(np.median([fn(r) for r in p7_rows if r["label"] == i])) for i, c in enumerate(CLASSES)},
            nov18={c: float(np.median([fn(r) for r in ext_rows if r["label"] == i])) for i, c in enumerate(CLASSES)},
            p7_session_median=float(np.median([fn(r) for r in p7_session])),
            nov18_session_median=float(np.median([fn(r) for r in nov_session])))
    return out


def reproduction(report, run02, test_meta, cv):
    path = run02/"results.json"
    if not path.exists():
        return dict(status="run-02 results not found")
    prior = json.loads(path.read_text())["models"]
    names = dict(existing_csi_rf="rf_deployed", statistical_logistic="logistic_existing",
                 cnn1d="cnn1d", cnn2d="cnn2d", tcn="tcn", gru="gru")
    out = {}
    for old, new in names.items():
        a, b = prior[old], report["cv"][new]
        out[new] = dict(run02_macro_f1=a["macro_f1"], run03_macro_f1=b["macro_f1"],
                        run02_confusion=a["confusion_matrix"], run03_confusion=b["confusion_matrix"],
                        identical=abs(a["macro_f1"]-b["macro_f1"]) < 1e-9 and a["confusion_matrix"] == b["confusion_matrix"])
    # Window-level check of the deployed RF against run-02's stored Wi-Fi expert probabilities.
    stored = {}
    for line in (run02/"predictions.jsonl").read_text().splitlines():
        r = json.loads(line)
        stored[(r["trial"], r["end_ns"])] = np.array(r["probabilities"]["wifi"])
    diffs = [np.abs(stored[(r["trial"], r["end_ns"])]-cv["rf_deployed"]["p"][i]).max()
             for i, r in enumerate(test_meta) if (r["trial"], r["end_ns"]) in stored]
    out["rf_deployed_window_check"] = dict(matched_windows=len(diffs), of=len(test_meta),
                                           max_abs_probability_difference=float(max(diffs)) if diffs else None)
    return out


def capabilities(trials, streams, rows, fold, engine, full_train, y_all, out):
    import phantom_adaptive as A
    import phantom_five_prelim as P7
    from scipy.stats import spearmanr
    # Within-session thresholds from static EMPTY windows (same session; qualitative use only).
    empty = [r for r in rows if r["label"] == 0]
    bg = lambda f, r: float(f.transform(r["aux"])["bg"][0])
    # Same-block reference: that block's static EMPTY trial, recorded before its event trials, like a
    # per-visit empty-room calibration. Its threshold is in-sample and therefore optimistic.
    block_fold = {b: FoldTransform().fit([r["aux"] for r in rows if r["block"] == b], [r["label"] for r in rows if r["block"] == b])
                  for b in sorted({r["block"] for r in rows})}
    thr = dict(motion=float(np.quantile([r["motion"] for r in empty], .95)),
               change=float(np.quantile([bg(fold, r) for r in empty], .95)),
               change_block={f"B{b:02d}": float(np.quantile([bg(f, r) for r in empty if r["block"] == b], .95)) for b, f in block_fold.items()})
    static_change = {}
    for tid in sorted({r["trial"] for r in rows}):
        sel = [r for r in rows if r["trial"] == tid]
        static_change[tid] = dict(label=CLASSES[sel[0]["label"]], median_change_pooled_ref_db=float(np.median([bg(fold, r) for r in sel])),
                                  median_change_same_block_ref_db=float(np.median([bg(block_fold[sel[0]["block"]], r) for r in sel])),
                                  median_motion_index=float(np.median([r["motion"] for r in sel])))
    rf_new = feature_model("rf").fit(np.stack([vector(r, r["fold_all"], MAIN_GROUPS) for r in full_train]), y_all)

    def above(sel, key, limit):
        return float(np.mean([w[key] > limit for w in sel])) if sel else None

    events = []
    for t in [t for t in trials if t["kind"] == "event"]:
        tl = []
        bthr = thr["change_block"][f"B{t['block']:02d}"]
        for end in range(t["start_ns"]+WINDOW_NS, t["end_ns"]+1, HOP_NS):
            r = csi_window_row(t["points"]["csi1"], streams[t["recording_id"]], end, need_tensor=False)
            if r is None:
                continue
            fa = fold.transform(r["aux"])
            radar = {sid: A.radar_features(A.clean(t["points"][sid], end), end)[1].get("moving_energy") for sid in A.RADARS}
            tl.append(dict(t_s=(end-t["start_ns"])/1e9, motion=r["motion"], change=float(fa["bg"][0]),
                           change_block=bg(block_fold[t["block"]], r), doppler_log=doppler_log(r["base"]),
                           p_occupied_rf_deployed=float(1-engine.models["csi1"].predict_proba(r["existing"][None])[0][0]),
                           p_occupied_rf_new=float(1-rf_new.predict_proba(vector(r, fa, MAIN_GROUPS)[None])[0][0]),
                           **{k+"_moving_energy": v for k, v in radar.items()}))
        item = dict(recording_id=t["recording_id"], activity=t["activity"], count=t["count"], notes=t["notes"],
                    windows=len(tl), block_change_threshold_db=bthr, timeline=tl)

        def summary(sel):
            return dict(windows=len(sel), motion_above_empty_p95=above(sel, "motion", thr["motion"]),
                        change_above_empty_p95=above(sel, "change", thr["change"]),
                        change_same_block_above_p95=above(sel, "change_block", bthr),
                        median_change_same_block_db=float(np.median([w["change_block"] for w in sel])) if sel else None,
                        rf_deployed_occupied=above(sel, "p_occupied_rf_deployed", .5 - 1e-12),
                        rf_new_occupied=above(sel, "p_occupied_rf_new", .5 - 1e-12))
        if t["activity"] == "ENTRY_EXIT":
            item["phases"] = [dict(reference=ref, interval_s=[a, b], **summary([w for w in tl if w["t_s"]-4 >= a and w["t_s"] <= b]))
                              for ref, a, b in P7.ENTRY_EXIT_REFERENCE]
            item["basis"] = "Planned cue times (enter 10 s, still 20 s, exit 30 s); not measured crossings"
        else:
            item.update(summary(tl), basis="Person present throughout (declared count 1); disturbance timing not logged")
        events.append(item)
    # Motion intensity vs radar moving energy (weak reference, not ground truth).
    corr = {}
    rng = np.random.default_rng(SEED+2)
    trial_ids = sorted({r["trial"] for r in rows})
    measures = dict(motion_index=lambda r: r["motion"], doppler_0p5_2p5hz=lambda r: doppler_log(r["base"]),
                    phase_temporal_std=lambda r: float(r["base"]["phase"][8]))
    for sid in A.RADARS:
        use = [r for r in rows if r[sid+"_moving_energy"] is not None]
        for mname, fn in measures.items():
            x = np.array([fn(r) for r in use])
            e = np.array([r[sid+"_moving_energy"] for r in use])
            tr = np.array([r["trial"] for r in use])
            idx = {t: np.flatnonzero(tr == t) for t in trial_ids}
            boot = []
            for _ in range(2000):
                sel = np.concatenate([idx[t] for t in rng.choice(trial_ids, len(trial_ids))])
                s = spearman(x[sel], e[sel])
                if s is not None:
                    boot.append(s)
            within = {t: spearman(x[idx[t]], e[idx[t]]) for t in trial_ids}
            per_class = {c: spearman(x[[r["label"] == i for r in use]], e[[r["label"] == i for r in use]]) for i, c in enumerate(CLASSES)}
            corr[f"{sid}:{mname}"] = dict(pooled_spearman=spearman(x, e), pooled_ci95_trial_bootstrap=ci(boot), windows=len(use),
                                          within_class=per_class, within_trial=within,
                                          within_trial_median=float(np.median([v for v in within.values() if v is not None])))
    event_corr = {}
    for ev in events:
        if ev["activity"] == "ENTRY_EXIT":
            for sid in A.RADARS:
                pairs = [(w["motion"], w[sid+"_moving_energy"]) for w in ev["timeline"] if w[sid+"_moving_energy"] is not None]
                if len(pairs) >= 3:
                    event_corr[f"{ev['recording_id']}:{sid}"] = dict(spearman_motion_vs_moving_energy=spearman(*map(np.array, zip(*pairs))), windows=len(pairs))
    plot_events(events, thr, out)
    plot_radar(rows, out)
    return dict(event_thresholds=dict(thr, basis="95th percentile over all P7 static EMPTY windows (same session; qualitative)",
                                      change_block_basis="95th percentile of the same block's static EMPTY windows against their own median (in-sample, optimistic)",
                                      post_hoc_note="The same-block reference was added after a debug run showed the pooled-reference change score is dominated by between-block EMPTY drift"),
                static_trial_change=static_change, events=events, radar_correlation=corr, radar_correlation_entry_exit=event_corr,
                radar_caveat="Radar moving energy is a weak reference from a different sensor, not ground truth. Windows overlap (1 s hop), so pooled correlations mix class effects with within-activity intensity.")


# ---------------------------------------------------------------------------- plots

def plots(report, boot, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    main = list(REFERENCE_MODELS)+list(CANDIDATES)
    cvr, ex = report["cv"], report["external"]["variants"]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    xs = np.arange(len(main))
    f1 = [cvr[m]["macro_f1"] for m in main]
    err = np.array([[f-cvr[m]["macro_f1_ci95"][0], cvr[m]["macro_f1_ci95"][1]-f] for m, f in zip(main, f1)]).T
    ax.bar(xs-.2, f1, .4, yerr=err, capsize=3, color="#3276b5", label="P7 block-held-out (95% cluster CI)")
    ef = [ex["unadapted"][m]["macro_f1"] for m in main]
    ax.bar(xs+.2, ef, .4, color="#c47a2c", label="External Nov-18, unadapted")
    ax.plot(xs+.2, [ex["session_robust"].get(m, {}).get("macro_f1", np.nan) for m in main], "kD", ms=5, label="External, session-robust")
    ax.set_xticks(xs, main, rotation=35, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Macro F1")
    ax.axhline(1/3, color="grey", lw=.8, ls=":")
    ax.legend(fontsize=8)
    ax.set_title("CSI-only models · run-03 · small data (54 P7 / %d Nov-18 test windows)" % report["external"]["windows"])
    fig.tight_layout()
    fig.savefig(out/"model-comparison.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, len(main), figsize=(2.1*len(main), 4.6))
    for j, m in enumerate(main):
        for i, (title, cm) in enumerate([("P7", cvr[m]["confusion_matrix"]), ("Nov-18", ex["unadapted"][m]["confusion_matrix"])]):
            ax = axes[i, j]
            cm = np.array(cm)
            ax.imshow(cm, cmap="Blues")
            for a in range(3):
                for b in range(3):
                    ax.text(b, a, str(cm[a, b]), ha="center", va="center", fontsize=8)
            ax.set_xticks(range(3), ["E", "S", "W"])
            ax.set_yticks(range(3), ["E", "S", "W"])
            ax.set_title(f"{m}\n{title}", fontsize=7)
    fig.suptitle("Confusion matrices (rows actual, cols predicted)")
    fig.tight_layout()
    fig.savefig(out/"confusion-matrices.png", dpi=160)
    plt.close(fig)
    others = [m for m in report["cv"] if m != BASELINE]
    fig, ax = plt.subplots(figsize=(8, .32*len(others)+1.5))
    for i, m in enumerate(others):
        d = cvr[m]["paired_vs_baseline"]
        ax.plot(d["gain_ci95"], [i, i], color="#3276b5" if m in CANDIDATES else "#999")
        ax.plot(d["macro_f1_gain"], i, "o", color="#3276b5" if m in CANDIDATES else "#999")
        ax.plot(list(d["fold_gain"].values()), [i]*3, "x", color="#c0392b", ms=4)
    ax.axvline(0, color="k", lw=.8)
    ax.axvline(.05, color="green", lw=.8, ls="--")
    ax.set_yticks(range(len(others)), others, fontsize=7)
    ax.set_xlabel("Macro F1 minus deployed RF (dot pooled, bar 95% paired cluster CI, x per fold)")
    fig.tight_layout()
    fig.savefig(out/"paired-differences.png", dpi=160)
    plt.close(fig)


def plot_events(events, thr, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(events), 1, figsize=(10, 2.6*len(events)), squeeze=False)
    for ax, ev in zip(axes[:, 0], events):
        tl = ev["timeline"]
        t = [w["t_s"] for w in tl]
        ax.plot(t, [w["motion"]/thr["motion"] for w in tl], label="CSI motion index / EMPTY p95")
        ax.plot(t, [w["change"]/thr["change"] for w in tl], label="Background change (pooled ref) / pooled EMPTY p95")
        ax.plot(t, [w["change_block"]/ev["block_change_threshold_db"] for w in tl], label="Background change (same-block ref) / block EMPTY p95")
        ax.plot(t, [w["p_occupied_rf_deployed"] for w in tl], "--", label="P(occupied) deployed RF")
        ax2 = ax.twinx()
        ax2.plot(t, [np.nan if w["radar1_moving_energy"] is None else w["radar1_moving_energy"] for w in tl],
                 color="grey", lw=.8, label="radar1 moving energy (weak ref)")
        ax2.set_ylabel("radar energy", fontsize=7)
        ax.axhline(1, color="k", lw=.6, ls=":")
        if ev["activity"] == "ENTRY_EXIT":
            for c in (10, 20, 30):
                ax.axvline(c, color="red", lw=.7, ls="--")
        ax.set_title(f"{ev['recording_id']} (planned cues dashed red; window end time)", fontsize=9)
        ax.set_xlabel("seconds after trial start")
        ax.legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    fig.savefig(out/"event-timelines.png", dpi=150)
    plt.close(fig)


def plot_radar(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, sid in zip(axes, ("radar1", "radar2")):
        for i, c in enumerate(CLASSES):
            sel = [r for r in rows if r["label"] == i and r[sid+"_moving_energy"] is not None]
            ax.scatter([r[sid+"_moving_energy"] for r in sel], [r["motion"] for r in sel], s=8, label=c)
        ax.set_xlabel(f"{sid} moving energy (weak reference)")
        ax.set_ylabel("CSI motion index")
        ax.set_yscale("log")
        ax.legend(fontsize=7)
    fig.suptitle("CSI motion index vs radar moving energy, P7 static trials (1 s hop, overlapping windows)")
    fig.tight_layout()
    fig.savefig(out/"motion-vs-radar.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- report

def render(r):
    f = lambda v: "n/a" if v is None else f"{v:.3f}"
    cvr, ex = r["cv"], r["external"]["variants"]
    rule = r["promotion_rule"]
    lines = ["# CSI-only capability and model study, run-03", "",
             f"Status: {r['status']}. {r['caveat']}", "",
             "## Pre-registered promotion rule (fixed in code before results)", "",
             f"A candidate ({', '.join(rule['candidates'])}) replaces the deployed RF only if: pooled block-held-out macro-F1 gain "
             f">= {rule['min_macro_f1_gain']}; the paired stratified cluster-bootstrap 95% CI of the gain excludes 0; the gain is "
             "positive in all 3 folds; and its unadapted external Nov-18 macro F1 is not below the deployed final RF's. Otherwise: keep "
             "the deployed RF. Report only; nothing is replaced.", "",
             "## Data", "",
             f"- P7-S01: {sum(s['test_windows'] for s in r['splits'])} test windows (4 s, eval hop 4 s), training hop 1 s, "
             f"3 whole-block folds; excluded: {', '.join(e['recording_id'] for e in r['excluded_trials'])}.",
             f"- Nov-18 S01 (external, older auto-scale firmware, never trained on): {r['external']['windows']} windows from "
             f"{len(r['external']['segments'])} segments {r['external']['windows_per_class']}. Raw serial check ok: "
             f"{r['external']['raw_serial_check'].get('ok')}.",
             f"- Phase from raw I/Q: available ({r['phase_access']['check']}).", "",
             "## Reproduction of run-02", ""]
    for k, v in r["reproduction"].items():
        if k == "rf_deployed_window_check":
            lines.append(f"- Deployed RF window probabilities vs run-02 stored Wi-Fi expert: {v['matched_windows']}/{v['of']} windows matched, "
                         f"max |diff| {v['max_abs_probability_difference']}.")
        elif isinstance(v, dict):
            lines.append(f"- {k}: run-02 {f(v['run02_macro_f1'])}, run-03 {f(v['run03_macro_f1'])}, identical: {v['identical']}")
    lines += ["", "## Main results", "",
              "Occupancy = P(EMPTY) <= 0.5. FPR = EMPTY windows called occupied. Latency = single-window model inference on "
              f"precomputed input (median ms). New feature extraction median {r['latency']['feature_extraction_new_median_ms']:.2f} ms/window.", "",
              "| model | role | P7 macro F1 [95% CI] | acc | occ acc | occ FPR | gain vs RF [95% CI] | fold gains | Nov-18 F1 [95% CI] | Nov-18 occ acc | Nov-18 occ FPR | Nov-18 F1 session-robust | latency ms |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in list(REFERENCE_MODELS)+list(CANDIDATES):
        c, e = cvr[m], ex["unadapted"][m]
        sr = ex["session_robust"].get(m)
        pv = c.get("paired_vs_baseline")
        gain = "-" if pv is None else f"{pv['macro_f1_gain']:+.3f} [{pv['gain_ci95'][0]:+.3f}, {pv['gain_ci95'][1]:+.3f}]"
        folds = "-" if pv is None else " ".join(f"{v:+.2f}" for v in pv["fold_gain"].values())
        lines.append(f"| {m} | {c['role']} | {f(c['macro_f1'])} [{f(c['macro_f1_ci95'][0])}, {f(c['macro_f1_ci95'][1])}] | {f(c['accuracy'])} | "
                     f"{f(c['occupancy_accuracy'])} | {f(c['occupancy_fpr'])} | {gain} | {folds} | {f(e['macro_f1'])} "
                     f"[{f(e['macro_f1_ci95'][0])}, {f(e['macro_f1_ci95'][1])}] | {f(e['occupancy_accuracy'])} | {f(e['occupancy_fpr'])} | "
                     f"{f(sr['macro_f1']) if sr else 'n/a (fixed model)'} | {c['inference_median_ms']:.2f} |")
    lines += ["", "rf_deployed: CV uses the deployed holdout-B0x experts (as run-02); external uses the deployed `final` expert. "
              "Session-robust variant needs retraining, so the deployed RF has no session-robust entry; compare with rf_existing_retrained. "
              "A macro F1 of 0.167 means every window was assigned to one class.", "",
              f"Session-robust normalization: {r['external']['normalization']['session_robust']} "
              f"({r['external']['session_normalization_windows']}).", "",
              "### External cohort shift (per-class medians; P7 static training windows vs Nov-18 test windows)", "",
              "| scalar | P7 E / S / W | Nov-18 E / S / W | whole-session median P7 / Nov-18 |", "|---|---|---|---|"]
    for k, v in r["external"]["cohort_shift"].items():
        lines.append(f"| {k} | {' / '.join(f'{v['p7'][c]:.4g}' for c in CLASSES)} | {' / '.join(f'{v['nov18'][c]:.4g}' for c in CLASSES)} | "
                     f"{v['p7_session_median']:.4g} / {v['nov18_session_median']:.4g} |")
    lines += ["", "## Promotion verdict", "", f"**{r['promotion']['verdict']}** ({r['promotion']['multiplicity_note']}).", "",
              "| candidate | gain>=0.05 | CI excludes 0 | all folds + | external not worse | passes |", "|---|---|---|---|---|---|"]
    for v in r["promotion"]["per_candidate"]:
        c = v["checks"]
        lines.append(f"| {v['model']} | {c['gain_ge_0_05']} | {c['ci_excludes_zero']} | {c['positive_every_fold']} | {c['external_not_worse']} | {v['passes']} |")
    lines += ["", "## Per-class P7 results (precision/recall/F1)", "", "| model | EMPTY | STATIONARY | WALKING |", "|---|---|---|---|"]
    for m in list(REFERENCE_MODELS)+list(CANDIDATES):
        pc = cvr[m]["per_class"]
        lines.append(f"| {m} | " + " | ".join(f"{pc[c]['precision']:.2f}/{pc[c]['recall']:.2f}/{pc[c]['f1']:.2f}" for c in CLASSES)+" |")
    lines += ["", "## Feature-group ablation (RF, exploratory, not eligible for promotion)", "",
              "| model | P7 macro F1 [95% CI] | gain vs RF | Nov-18 F1 unadapted | Nov-18 F1 session-robust |", "|---|---|---|---|---|"]
    for m in [k for k in cvr if cvr[k]["role"].startswith("ablation")]:
        c = cvr[m]
        lines.append(f"| {m} | {f(c['macro_f1'])} [{f(c['macro_f1_ci95'][0])}, {f(c['macro_f1_ci95'][1])}] | "
                     f"{c['paired_vs_baseline']['macro_f1_gain']:+.3f} | {f(ex['unadapted'][m]['macro_f1'])} | {f(ex['session_robust'][m]['macro_f1'])} |")
    cap = r["capabilities"]
    lines += ["", "## Capabilities beyond EMPTY/STATIONARY/WALKING", "",
              f"Thresholds: {cap['event_thresholds']['basis']}: motion index {cap['event_thresholds']['motion']:.4f}, "
              f"background change (pooled EMPTY reference) {cap['event_thresholds']['change']:.3f} dB; same-block reference thresholds "
              f"{ {k: round(v, 3) for k, v in cap['event_thresholds']['change_block'].items()} } dB ({cap['event_thresholds']['change_block_basis']}). "
              f"{cap['event_thresholds']['post_hoc_note']}. n=2 trials per event type; no accuracy claim. Fractions are of overlapping 1 s-hop windows.", "",
              "Static-trial drift (median background change, dB):", "",
              "| trial | label | pooled EMPTY ref | same-block EMPTY ref | motion index |", "|---|---|---|---|---|"]
    for k, v in cap["static_trial_change"].items():
        lines.append(f"| {k} | {v['label']} | {v['median_change_pooled_ref_db']:.2f} | {v['median_change_same_block_ref_db']:.2f} | {v['median_motion_index']:.4f} |")
    lines += ["", "| event trial | reference phase | windows | motion>p95 | change>p95 (pooled) | change>p95 (same block) | median change same block dB | deployed RF occupied | rf_new occupied |",
              "|---|---|---|---|---|---|---|---|---|"]
    for ev in cap["events"]:
        for p in ev["phases"] if ev["activity"] == "ENTRY_EXIT" else [dict(ev, reference=f"OCCUPIED throughout ({ev['notes'].strip()})", interval_s="all")]:
            lines.append(f"| {ev['recording_id']} | {p['reference']} {p['interval_s']} | {p['windows']} | {f(p['motion_above_empty_p95'])} | "
                         f"{f(p['change_above_empty_p95'])} | {f(p['change_same_block_above_p95'])} | {f(p['median_change_same_block_db'])} | "
                         f"{f(p['rf_deployed_occupied'])} | {f(p['rf_new_occupied'])} |")
    lines += ["", f"Motion intensity vs radar moving energy ({cap['radar_caveat']}):", "",
              "| pair | pooled Spearman [trial-bootstrap 95% CI] | within EMPTY / STATIONARY / WALKING | median within-trial |", "|---|---|---|---|"]
    for k, v in cap["radar_correlation"].items():
        wc = v["within_class"]
        lines.append(f"| {k} | {f(v['pooled_spearman'])} [{f(v['pooled_ci95_trial_bootstrap'][0])}, {f(v['pooled_ci95_trial_bootstrap'][1])}] | "
                     f"{' / '.join(f(wc[c]) for c in CLASSES)} | {f(v['within_trial_median'])} |")
    for k, v in cap["radar_correlation_entry_exit"].items():
        lines.append(f"- Entry/exit {k}: Spearman motion vs moving energy {f(v['spearman_motion_vs_moving_energy'])} ({v['windows']} overlapping windows)")
    lines += ["", f"Multi-person: {cap['multi_person']['status']} ({cap['multi_person']['reason']}).", "",
              "## Limitations", "",
              "- One room, one participant, one placement. P7 test set is 9 trials (3 per class); the cluster bootstrap cannot represent "
              "between-session variance, so CIs are optimistic. Nov-18 shares room and participant, so it tests firmware/day shift, not new rooms.",
              "- B03 static trial notes (including EMPTY) mention a person, changing lighting and music; the notes appear to be carried over "
              "from the environment trial form and were not used. Declared count for B03-01-EMPTY is 0.",
              "- Phase sanitization removes per-packet linear slope and offset only; single-antenna boards have no shared phase reference.",
              "- Entry/exit uses planned cue times, not measured crossings. Radar is not ground truth.",
              "- Bedroom recordings are unlabeled and were not used.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recordings", type=Path, default=Path("recordings/phase7/P7-S01"))
    p.add_argument("--deployment", type=Path, default=Path("experiments/phase8-adaptive-20261128/run-01"))
    p.add_argument("--dataset", type=Path, default=Path("datasets/presence"))
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reps", type=int, default=BOOT_REPS)
    a = p.parse_args()
    run(a.recordings, a.deployment, a.dataset, a.root, a.output, a.reps)
