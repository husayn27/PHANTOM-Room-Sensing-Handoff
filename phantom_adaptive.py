"""Phase 8 adaptive five-stream fusion engine. Exploratory and within-session; not independently validated.

Radar 1, radar 2 and Wi-Fi CSI each have a separately trained expert and are combined at the decision
level, so a person seen by only one radar is not overruled by the other radar. Accelerometer and light
are environmental context only and never vote on occupancy. Every expert has its own data-sufficiency
gate, so the engine degrades to whichever sensors remain instead of returning UNKNOWN for the whole
system. Fusion changes motivated by the previously examined B02-06 failure are exploratory.
"""
import argparse
import bisect
import json
from pathlib import Path
import platform
import time

import numpy as np

from csi_evaluation import classification_metrics
from phantom_five import RATES
from phantom_five_research import channels
from phantom_recording import sha, write_new

STATUS = "EXPLORATORY_WITHIN_SESSION"
CAVEAT = ("Exploratory within-session engine: one visit, one room, one participant, fixed placement and trial "
          "order. Fusion rules were revised after examining a known failure; not independently validated.")
CLASSES = ("EMPTY", "STATIONARY", "WALKING")
RADARS = ("radar1", "radar2")
EXPERTS = ("radar1", "radar2", "csi1")
CONTEXT = ("accelerometer1", "light1")
STEP_NS, STEPS, TOL_NS = 200_000_000, 20, 250_000_000
WINDOW_NS = 4_000_000_000
SPAN_NS = WINDOW_NS+TOL_NS
MIN_RADAR_STEPS = 15
MIN_CSI_PACKETS = 8
MIN_CONTEXT_SAMPLES = 20
CSI_BANDS = 8
TREES = 200
SEED = 1729
# Context thresholds come from static trials only: worst static dark fraction 0.13, magnitude std <= 0.028 m/s2,
# tilt <= 0.42 degrees. Event trials were not used to set them.
FUSION = dict(occupied=.5, csi_activity_weight=.5, light_dark=.25, light_change_fraction=.25,
              vibration_std=.08, tilt_deg=2.)
STRATEGIES = ("adaptive", "any_radar", "mean", "firmware_or")
LABELS = dict(radar1="Radar 1", radar2="Radar 2", csi1="Wi-Fi CSI", accelerometer1="Accelerometer", light1="Light")


def occupancy(label):
    return "UNKNOWN" if label not in CLASSES else "VACANT" if label == "EMPTY" else "OCCUPIED"


def clean(points, end_ns, span_ns=SPAN_NS):
    """Valid samples in (end-span, end], assuming per-stream receipt order."""
    times = [p["host_ns"] for p in points]
    lo, hi = bisect.bisect_right(times, end_ns-span_ns), bisect.bisect_right(times, end_ns)
    return [p for p in points[lo:hi] if p["values"] is not None]


def radar_grid(points, end_ns):
    """Causal 5 Hz grid with the same 250 ms age rule as the recording profile; None where stale."""
    pts = [p for p in points if p["values"] is not None]
    times = [p["host_ns"] for p in pts]
    grid = []
    for i in range(STEPS):
        t = end_ns-(STEPS-1-i)*STEP_NS
        j = bisect.bisect_right(times, t)-1
        grid.append(pts[j]["values"] if j >= 0 and t-times[j] <= TOL_NS else None)
    return grid


def radar_features(points, end_ns):
    grid = radar_grid(points, end_ns)
    rows = [channels("radar", v) for v in grid if v is not None]
    info = dict(steps=len(rows), required=MIN_RADAR_STEPS)
    if len(rows) < MIN_RADAR_STEPS:
        return None, info
    x = np.array(rows, dtype=float)
    info.update(presence=float(x[:, 0].mean()), moving=float(x[:, 1].mean()), stationary=float(x[:, 2].mean()),
                moving_energy=float(x[:, 6].mean()*100), stationary_energy=float(x[:, 7].mean()*100),
                detection_m=float(x[:, 5].mean()))
    return np.concatenate([x.mean(0), x.std(0), x.max(0)-x.min(0), np.abs(np.diff(x, axis=0)).mean(0)]), info


def at_training_rate(w, rate_hz=RATES["csi1"]):
    """Keep every k-th transmitter packet when CSI arrives faster than the experts' training rate.

    Features use consecutive-packet differences and correlations, so they scale with packet spacing;
    feeding 20 Hz packets to 5 Hz-trained experts would understate motion. k comes from the
    transmitter counter over the radio clock, so loss does not bias it and k == 1 at 5 Hz.
    """
    if len(w) < 2 or any(p.get("sequence") is None or p.get("device_us") is None for p in w):
        return w
    span_s = (w[-1]["device_us"]-w[0]["device_us"])/1e6
    steps = w[-1]["sequence"]-w[0]["sequence"]
    if span_s <= 0 or steps <= 0:
        return w
    k = round(steps/span_s/rate_hz)
    return w if k <= 1 else [p for p in w if p["sequence"] % k == 0]


def csi_features(points, end_ns, variant="dynamic"):
    """Packet-based features from whatever packets arrived; tolerant to drops, gain-normalized per packet.

    Absolute amplitude and RSSI levels are excluded: their static-person effect reverses between blocks.
    """
    w = [p for p in points if end_ns-WINDOW_NS < p["host_ns"] <= end_ns and p["values"] is not None]
    received = len(w)
    w = at_training_rate(w)
    info = dict(packets=len(w), expected=int(WINDOW_NS/1e9*RATES["csi1"]), required=MIN_CSI_PACKETS,
                received=received)
    if len(w) < MIN_CSI_PACKETS:
        return None, info
    a = np.array([p["values"]["spectrum"] for p in w], dtype=float)
    r = np.array([p["values"]["rssi"] for p in w], dtype=float)
    n = a/np.maximum(a.mean(1, keepdims=True), 1e-6)
    c = n-n.mean(1, keepdims=True)
    norms = np.linalg.norm(c, axis=1)
    corr = (c[1:]*c[:-1]).sum(1)/np.maximum(norms[1:]*norms[:-1], 1e-12)
    motion = float(1-corr.mean())
    bands = lambda v: v.reshape(CSI_BANDS, -1).mean(1)
    dynamic = np.concatenate([bands(n.std(0)), bands(np.abs(np.diff(n, axis=0)).mean(0)),
                              [motion, float((a.std(0)/np.maximum(a.mean(0), 1e-6)).mean()),
                               float(r.std()), float(np.abs(np.diff(r)).mean())]])
    info.update(motion=motion, rssi=float(r.mean()))
    if variant == "dynamic":
        return dynamic, info
    if variant != "shape":
        raise ValueError("Unknown CSI feature variant")
    return np.concatenate([dynamic, bands(n.mean(0))]), info


def context_features(accel, light, end_ns, reference, cfg=FUSION):
    """Environmental context only. Returns flags that adjust trust and explanations, never occupancy."""
    out = dict(light=None, accelerometer=None, flags=[])
    lv = np.array([p["values"]["adc_raw"] for p in light if end_ns-WINDOW_NS < p["host_ns"] <= end_ns
                   and p["values"] is not None], dtype=float)
    if len(lv) >= MIN_CONTEXT_SAMPLES:
        dark = cfg["light_dark"]*reference["light_adc"]
        fraction = float((lv < dark).mean())
        state = "DARK" if np.median(lv) < dark else "CHANGING" if fraction >= cfg["light_change_fraction"] else "STABLE"
        out["light"] = dict(state=state, level_adc=float(lv.mean()), dark_fraction=fraction,
                            fluctuation=float((lv.max()-lv.min())/reference["light_adc"]))
        if state != "STABLE":
            out["flags"].append("LIGHTS_OFF" if state == "DARK" else "LIGHTING_CHANGING")
    av = np.array([p["values"]["xyz_m_s2"] for p in accel if end_ns-WINDOW_NS < p["host_ns"] <= end_ns
                   and p["values"] is not None], dtype=float)
    if len(av) >= MIN_CONTEXT_SAMPLES:
        g = np.asarray(reference["gravity_m_s2"], dtype=float)
        u = av.mean(0)
        tilt = float(np.degrees(np.arccos(np.clip(u@g/max(np.linalg.norm(u)*np.linalg.norm(g), 1e-9), -1, 1))))
        vibration = float(np.linalg.norm(av, axis=1).std())
        out["accelerometer"] = dict(vibration_std=vibration, tilt_deg=tilt,
                                    disturbed=vibration > cfg["vibration_std"], moved=tilt > cfg["tilt_deg"])
        if vibration > cfg["vibration_std"]:
            out["flags"].append("VIBRATION")
        if tilt > cfg["tilt_deg"]:
            out["flags"].append("PLACEMENT_CHANGED")
    return out


def expert_features(sid, points, end_ns, variant):
    return radar_features(points, end_ns) if sid in RADARS else csi_features(points, end_ns, variant)


def activity(p):
    s = p[1]+p[2]
    return float(p[2]/s) if s > 0 else .5


def fuse(evidence, strategy, cfg=FUSION):
    """Returns class probabilities (or None) plus the fusion basis. Strategies are fixed rules, not learned."""
    ex = {k: v["p"] for k, v in evidence["experts"].items() if v["p"] is not None}
    radars = {r: ex[r] for r in RADARS if r in ex}
    csi = ex.get("csi1")
    if strategy == "firmware_or":
        infos = [evidence["experts"][r]["info"] for r in RADARS if evidence["experts"][r]["p"] is not None]
        if not infos:
            return None, "no radar"
        o = float(any(i["presence"] >= .5 for i in infos))
        return np.array([1-o, o, 0.]), "radar firmware presence flag, occupancy only"
    if strategy == "mean":
        if not ex:
            return None, "no expert"
        return np.mean(list(ex.values()), axis=0), "equal-weight average of available experts"
    if strategy == "any_radar":
        if not radars:
            return None, "no radar"
        occ = {r: 1-p[0] for r, p in radars.items()}
        o = max(occ.values())
        votes = [(occ[r], activity(p)) for r, p in radars.items() if occ[r] >= cfg["occupied"]] or \
                [(occ[r], activity(p)) for r, p in radars.items()]
        a = sum(w*x for w, x in votes)/max(sum(w for w, _ in votes), 1e-9)
        return np.array([1-o, o*(1-a), o*a]), "any radar detecting a person"
    if strategy != "adaptive":
        raise ValueError("Unknown strategy")
    ctx = evidence["context"]
    csi_weight = cfg["csi_activity_weight"]
    if ctx.get("accelerometer") and ctx["accelerometer"]["disturbed"]:
        csi_weight = 0.
    if radars:
        occ = {r: 1-p[0] for r, p in radars.items()}
        o = max(occ.values())
        if len(radars) < len(RADARS) and csi is not None and (1 - csi[0]) >= cfg["occupied"]:
            o = max(o, 1 - csi[0])
            basis = "single radar with CSI blindspot compensation, radar+CSI activity"
        else:
            basis = "radar occupancy (any radar), radar+CSI activity"
        votes = [(occ[r], activity(p)) for r, p in radars.items() if occ[r] >= cfg["occupied"]] or \
                [(occ[r], activity(p)) for r, p in radars.items()]
    elif csi is not None:
        o, basis, votes = 1-csi[0], "CSI fallback (no radar available)", []
        csi_weight = max(csi_weight, 1.)
    else:
        return None, "no occupancy sensor available"
    if csi is not None and csi_weight > 0:
        votes.append((csi_weight*(1-csi[0]), activity(csi)))
    a = sum(w*x for w, x in votes)/max(sum(w for w, _ in votes), 1e-9)
    return np.array([1-o, o*(1-a), o*a]), basis


class Engine:
    def __init__(self, models, reference, csi_variant="dynamic", cfg=FUSION, info=None):
        if set(models) != set(EXPERTS):
            raise ValueError("Engine needs radar1, radar2 and csi1 experts")
        self.models, self.reference, self.csi_variant, self.cfg = models, reference, csi_variant, cfg
        self.info = info or {}

    def evidence(self, points, end_ns, mask=()):
        """points: sid -> receipt-ordered samples. mask: sensors to treat as unavailable (simulation)."""
        ex = {}
        for sid in EXPERTS:
            if sid in mask:
                ex[sid] = dict(p=None, info={}, reason="Simulated unavailable")
                continue
            f, info = expert_features(sid, clean(points.get(sid, []), end_ns), end_ns, self.csi_variant)
            if f is None:
                need = (f"{info['steps']}/{STEPS} fresh radar samples" if sid in RADARS
                        else f"{info['packets']}/{info['expected']} CSI packets")
                ex[sid] = dict(p=None, info=info, reason="Insufficient data: "+need)
                continue
            p = self.models[sid].predict_proba(f[None, :])[0]
            ex[sid] = dict(p=p, info=info, reason=None)
        acc = [] if "accelerometer1" in mask else clean(points.get("accelerometer1", []), end_ns)
        light = [] if "light1" in mask else clean(points.get("light1", []), end_ns)
        return dict(experts=ex, context=context_features(acc, light, end_ns, self.reference, self.cfg))

    def decide(self, evidence, strategy="adaptive"):
        p, basis = fuse(evidence, strategy, self.cfg)
        ex, ctx = evidence["experts"], evidence["context"]
        available = [s for s in EXPERTS if ex[s]["p"] is not None]
        radars = [r for r in RADARS if r in available]
        occ = {s: float(1-ex[s]["p"][0]) for s in available}
        disagree_radars = len(radars) == 2 and (occ["radar1"] >= .5) != (occ["radar2"] >= .5)
        radar_occupied = any(occ[r] >= .5 for r in radars) if radars else None
        disagree_csi = "csi1" in occ and radar_occupied is not None and (occ["csi1"] >= .5) != radar_occupied
        if p is None:
            label = "UNKNOWN"
        elif strategy == "firmware_or":
            label = "STATIONARY" if p[1] else "EMPTY"
        else:
            label = CLASSES[int(np.argmax(p))]
        reliability = ("NONE" if p is None else "LOW" if not radars else
                       "HIGH" if len(radars) == 2 and not disagree_radars else "MEDIUM")
        if reliability in ("HIGH", "MEDIUM") and "PLACEMENT_CHANGED" in ctx["flags"]:
            reliability = "MEDIUM" if reliability == "HIGH" else "LOW"
        missing = [s for s in EXPERTS+CONTEXT if s not in available and not (
            s in CONTEXT and ctx["accelerometer" if s == "accelerometer1" else "light"] is not None)]
        mode = ("UNAVAILABLE" if p is None else "FULL" if not missing else
                "CSI_ONLY" if not radars else "DEGRADED")
        return dict(label=label, occupancy=occupancy(label) if strategy != "firmware_or" or p is None
                    else ("OCCUPIED" if p[1] else "VACANT"),
                    confidence=None if p is None else float(np.max(p)),
                    probabilities=None if p is None else {c: float(v) for c, v in zip(CLASSES, p)},
                    strategy=strategy, basis=basis, reliability=reliability, mode=mode,
                    available=available, missing=missing,
                    disagreement=dict(radars=disagree_radars, csi_vs_radar=disagree_csi),
                    experts={s: dict(label=None if ex[s]["p"] is None else CLASSES[int(np.argmax(ex[s]["p"]))],
                                     p_occupied=occ.get(s), confidence=None if ex[s]["p"] is None else float(np.max(ex[s]["p"])),
                                     probabilities=None if ex[s]["p"] is None else {c: float(v) for c, v in zip(CLASSES, ex[s]["p"])},
                                     info=ex[s]["info"], reason=ex[s]["reason"]) for s in EXPERTS},
                    context=ctx, explanation=self.explain(label, p, ex, ctx, occ, disagree_radars, disagree_csi, basis))

    def explain(self, label, p, ex, ctx, occ, disagree_radars, disagree_csi, basis):
        lines = []
        if p is None:
            return ["No radar or CSI data is fresh enough to decide; showing UNKNOWN rather than guessing."]
        lines.append(f"Decision: {label} via {basis}.")
        for r in RADARS:
            if r not in occ:
                lines.append(f"{LABELS[r]} unavailable ({ex[r]['reason']}); not counted as evidence of an empty room.")
                continue
            i = ex[r]["info"]
            seen = "detects a person" if occ[r] >= .5 else "sees no one"
            lines.append(f"{LABELS[r]} {seen} (P(occupied) {occ[r]:.2f}; firmware presence {i['presence']:.0%}, "
                         f"moving energy {i['moving_energy']:.0f}, stationary energy {i['stationary_energy']:.0f}).")
        if disagree_radars:
            lines.append("Radars disagree. A person outside one radar's coverage is expected, so one radar detecting "
                         "a person is enough for OCCUPIED (conservative any-radar rule).")
        if "csi1" in occ:
            i = ex["csi1"]["info"]
            lines.append(f"Wi-Fi CSI: {i['packets']}/{i['expected']} packets, motion index {i['motion']:.3f}; "
                         f"used for activity{' and as occupancy fallback' if not any(r in occ for r in RADARS) else ''}"
                         f"{' (disagrees with radar occupancy)' if disagree_csi else ''}.")
        else:
            lines.append(f"Wi-Fi CSI unavailable ({ex['csi1']['reason']}); decision uses radar only.")
        light, accel = ctx["light"], ctx["accelerometer"]
        if light:
            lines.append(f"Light {light['state'].lower()} (ADC {light['level_adc']:.0f}); context only, never occupancy evidence.")
        if accel and accel["disturbed"]:
            lines.append("Accelerometer vibration: CSI motion evidence ignored for activity this window.")
        if accel and accel["moved"]:
            lines.append(f"Sensor platform tilted {accel['tilt_deg']:.1f} degrees from training placement; reliability reduced.")
        return lines

    def step(self, points, end_ns, mask=(), strategy="adaptive"):
        start = time.perf_counter()
        out = self.decide(self.evidence(points, end_ns, mask), strategy)
        out.update(compute_ms=(time.perf_counter()-start)*1000, window_end_ns=end_ns, status=STATUS, caveat=CAVEAT,
                   simulated_mask=sorted(mask), **self.info)
        return out


def train_expert(x, y):
    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(n_estimators=TREES, min_samples_leaf=2, class_weight="balanced",
                                   random_state=SEED, n_jobs=1)
    model.fit(np.asarray(x), np.array([CLASSES.index(v) for v in y]))
    if list(model.classes_) != list(range(len(CLASSES))):
        raise ValueError("Training data must contain every class")
    return model


def reference_context(trials):
    light = [p["values"]["adc_raw"] for t in trials for p in t["points"]["light1"] if p["values"]]
    accel = [p["values"]["xyz_m_s2"] for t in trials for p in t["points"]["accelerometer1"] if p["values"]]
    return dict(light_adc=float(np.median(light)), gravity_m_s2=np.median(np.array(accel), 0).tolist(),
                basis="Median of static training trials")


def save_models(folder, models):
    import joblib
    folder.mkdir(parents=True, exist_ok=False)
    out = {}
    for sid, model in models.items():
        joblib.dump(model, folder/f"{sid}.joblib", compress=3)
        out[sid] = dict(file=f"{folder.name}/{sid}.joblib", sha256=sha(folder/f"{sid}.joblib"))
    return out


def versions():
    import sklearn
    return dict(python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
                machine=platform.machine())


def load_engine(folder, model_set="final", allow_version_mismatch=False):
    """Loads hash-checked local joblib experts. Joblib is pickle: only load deployments you created."""
    import joblib
    folder = Path(folder)
    dep = json.loads((folder/"deployment.json").read_text())
    if dep.get("status") != STATUS or tuple(dep["classes"]) != CLASSES:
        raise ValueError("Not a phase 8 adaptive deployment")
    here = versions()
    if dep["versions"]["sklearn"].split(".")[:2] != here["sklearn"].split(".")[:2] and not allow_version_mismatch:
        raise ValueError(f"Models were saved with scikit-learn {dep['versions']['sklearn']} but {here['sklearn']} is "
                         "installed; retrain on this device with phantom_adaptive.py")
    entry = dep["model_sets"][model_set]
    models = {}
    for sid, item in entry["experts"].items():
        path = folder/"models"/item["file"]
        if sha(path) != item["sha256"]:
            raise ValueError("Model file changed: "+item["file"])
        models[sid] = joblib.load(path)
    info = dict(model_set=model_set, csi_variant=dep["csi_variant"], training_trials=entry["training_trials"])
    return Engine(models, dep["reference"], dep["csi_variant"], dep["config"], info), dep


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Guided session folder with accepted phase 7 trials")
    p.add_argument("output", type=Path, help="New output folder")
    args = p.parse_args()
    from phantom_adaptive_eval import run
    result = run(args.root, args.output)
    print(json.dumps(result["headline"], indent=1))


if __name__ == "__main__":
    main()
