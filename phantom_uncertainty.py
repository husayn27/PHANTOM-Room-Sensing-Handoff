"""AI reliability & uncertainty analysis for the PHANTOM adaptive fusion (offline, recorded data only).

Answers four questions without touching live hardware or fabricating data:

1. Why were there zero UNKNOWN escalations across the 1,253 fault-injection windows?
   (Structural: the adaptive fusion returns None, hence UNKNOWN, only when no radar AND
   no CSI expert is available simultaneously. Every fault type in the current suite keeps
   at least one occupancy expert alive. The abstention path exists but is only reachable
   through a full sensor outage, demonstrated here explicitly.)
2. Is the system overconfident under degraded sensing? (Confidence calibration: ECE and
   reliability diagrams on 3-class and occupancy decisions, plus confidence behaviour
   under blind-radar out-of-distribution injection.)
3. Would an uncertainty-aware abstention policy help? (Selective prediction: coverage,
   accepted accuracy, accepted false-vacant/false-occupied rates for the never-abstain
   baseline, the system's own reliability-tier gate, confidence thresholds, and a
   disagreement veto. Operating thresholds are selected with a leakage-safe
   block-rotation protocol, never tuned on the full evaluation set.)
4. Do the system's own uncertainty signals (reliability tier, disagreement flags) carry
   information about error? (Conditional accuracy per tier/flag.)

Ground truth policy matches phantom_benchmarks: static trial labels outside guard zones
for 3-class; planned cue windows for ENTRY_EXIT occupancy.
"""
from typing import Any, Dict, List, Optional

import numpy as np

CLASSES = ["EMPTY", "STATIONARY", "WALKING"]
RELIABILITY_ORDER = ["NONE", "LOW", "MEDIUM", "HIGH"]
_SAMPLE_STEP_NS = 2_000_000_000


def _window(points_by_sensor, end_ns, span_ns):
    return {s: [p for p in pts if end_ns - span_ns <= p["host_ns"] <= end_ns] for s, pts in points_by_sensor.items()}


def collect_decision_records(app, sim_cfg: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Replays every trial and records one uncertainty record per evaluated decision window.

    sim_cfg: optional {"missing": [...], "csi_drop": float, "blind": str|None} fault injection,
    applied exactly as in phantom_benchmarks.run_failure_experiment.
    """
    import phantom_adaptive as A
    import phantom_five_prelim as P7
    from phantom_live8 import LOOKBACK_NS, blind, model_set_for, simulate
    from phantom_live9 import instant_reference

    sim_cfg = sim_cfg or {"missing": [], "csi_drop": 0.0, "blind": None}
    guard_ns = int(P7.GUARD_NS)
    records: List[Dict[str, Any]] = []

    for rid, trial in sorted(app.trials.items()):
        engine = app.engines[model_set_for(trial)]
        points_mod = trial["points"]
        if sim_cfg["blind"]:
            empty = app.empties.get(trial["block"])
            if empty is None:
                continue
            points_mod = dict(points_mod)
            points_mod[sim_cfg["blind"]] = blind(trial, sim_cfg["blind"], empty)

        end = trial["start_ns"] + int(A.WINDOW_NS)
        while end < trial["end_ns"]:
            s = (end - trial["start_ns"]) / 1e9
            is_static = trial["kind"] == "static"
            static_ok = is_static and guard_ns / 1e9 <= s <= trial["duration_s"] - guard_ns / 1e9
            ref = instant_reference(trial, end)
            if static_ok or (ref is not None and not is_static):
                pts = simulate(_window(points_mod, end, LOOKBACK_NS), sim_cfg)
                ev = engine.evidence(pts, end, set(sim_cfg["missing"]))
                d = engine.decide(ev, "adaptive")

                probs = d["probabilities"] or {}
                p_occ = (probs.get("STATIONARY", 0.0) + probs.get("WALKING", 0.0)) if probs else None
                occ_conf = max(p_occ, 1.0 - p_occ) if p_occ is not None else None
                exp = d["experts"]
                records.append({
                    "recording_id": rid,
                    "block": trial["block"],
                    "activity": trial["activity"],
                    "kind": trial["kind"],
                    "truth_cls": trial["label"] if static_ok else None,
                    "truth_occ": (A.occupancy(trial["label"]) if static_ok else ref["occupancy"]) if (static_ok or ref) else None,
                    "label": d["label"],
                    "occupancy": d["occupancy"],
                    "confidence": d["confidence"],
                    "occ_confidence": occ_conf,
                    "prob_empty": probs.get("EMPTY"),
                    "reliability": d["reliability"],
                    "mode": d["mode"],
                    "n_available": len(d["available"]),
                    "disagree_radars": bool(d["disagreement"]["radars"]),
                    "disagree_csi": bool(d["disagreement"]["csi_vs_radar"]),
                    "context_flags": list(d["context"]["flags"]),
                    "expert_labels": {k: v["label"] for k, v in exp.items()},
                    "expert_confidence": {k: v["confidence"] for k, v in exp.items()},
                })
            end += _SAMPLE_STEP_NS
    return records


# ----------------------------------------------------------------------------- calibration

def expected_calibration_error(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    n = len(conf)
    for i in range(bins):
        m = (conf >= edges[i]) & (conf < edges[i + 1] if i < bins - 1 else conf <= edges[i + 1])
        if m.sum() > 0:
            ece += (m.sum() / n) * abs(float(correct[m].mean()) - float(conf[m].mean()))
    return round(ece, 4)


def calibration_table(records: List[Dict[str, Any]], kind: str = "cls", bins: int = 10) -> Dict[str, Any]:
    """Reliability-diagram bins. kind='cls': 3-class on static windows; kind='occ': occupancy."""
    conf, corr = [], []
    for r in records:
        if kind == "cls":
            if r["truth_cls"] is None or r["confidence"] is None or r["label"] == "UNKNOWN":
                continue
            conf.append(r["confidence"])
            corr.append(1.0 if r["label"] == r["truth_cls"] else 0.0)
        else:
            if r["truth_occ"] is None or r["occ_confidence"] is None or r["occupancy"] == "UNKNOWN":
                continue
            conf.append(r["occ_confidence"])
            corr.append(1.0 if r["occupancy"] == r["truth_occ"] else 0.0)
    conf, corr = np.asarray(conf), np.asarray(corr)
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    for i in range(bins):
        m = (conf >= edges[i]) & (conf < edges[i + 1] if i < bins - 1 else conf <= edges[i + 1])
        if m.sum() > 0:
            rows.append({
                "bin": f"{edges[i]:.1f}-{edges[i+1]:.1f}",
                "n": int(m.sum()),
                "mean_confidence": round(float(conf[m].mean()), 4),
                "empirical_accuracy": round(float(corr[m].mean()), 4),
                "gap": round(float(conf[m].mean() - corr[m].mean()), 4),
            })
    return {
        "kind": kind, "n": int(len(conf)), "bins": rows,
        "ece": expected_calibration_error(conf, corr, bins) if len(conf) else None,
        "mean_confidence": round(float(conf.mean()), 4) if len(conf) else None,
        "accuracy": round(float(corr.mean()), 4) if len(conf) else None,
    }


# ----------------------------------------------------------------------------- selective prediction

def _occ_metrics(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
    scored = [r for r in sub if r["truth_occ"] is not None]
    if not scored:
        return {"n": 0}
    correct = sum(1 for r in scored if r["occupancy"] == r["truth_occ"])
    occ_idx = [r for r in scored if r["truth_occ"] == "OCCUPIED"]
    vac_idx = [r for r in scored if r["truth_occ"] == "VACANT"]
    fv = sum(1 for r in occ_idx if r["occupancy"] == "VACANT") / max(len(occ_idx), 1)
    fo = sum(1 for r in vac_idx if r["occupancy"] == "OCCUPIED") / max(len(vac_idx), 1)
    return {
        "n": len(scored),
        "accepted_occupancy_accuracy": round(correct / len(scored), 4),
        "accepted_false_vacant_rate": round(fv, 4),
        "accepted_false_occupied_rate": round(fo, 4),
    }


def evaluate_policy(records: List[Dict[str, Any]], name: str, accept_fn) -> Dict[str, Any]:
    accepted = [r for r in records if accept_fn(r)]
    out = {
        "policy": name,
        "coverage": round(len(accepted) / max(len(records), 1), 4),
        "abstention_rate": round(1 - len(accepted) / max(len(records), 1), 4),
    }
    out.update(_occ_metrics(accepted))
    cls = [r for r in accepted if r["truth_cls"] is not None]
    if cls:
        out["accepted_macro_accuracy_3cls"] = round(sum(1 for r in cls if r["label"] == r["truth_cls"]) / len(cls), 4)
    return out


def selective_prediction(records: List[Dict[str, Any]], confidence_thresholds=(0.6, 0.7, 0.8, 0.9, 0.95)) -> List[Dict[str, Any]]:
    """Compares abstention policies on occupancy decisions (the product-level metric)."""
    policies = [
        ("never_abstain (current system)", lambda r: True),
        ("reliability_gate (abstain on NONE/LOW)", lambda r: r["reliability"] in ("MEDIUM", "HIGH")),
        ("disagreement_veto (abstain on radar conflict)", lambda r: not r["disagree_radars"]),
        ("reliability_gate + disagreement_veto", lambda r: r["reliability"] in ("MEDIUM", "HIGH") and not r["disagree_radars"]),
    ]
    for t in confidence_thresholds:
        policies.append((f"occupancy_confidence >= {t:.2f}", lambda r, t=t: (r["occ_confidence"] or 0.0) >= t))
    return [evaluate_policy(records, name, fn) for name, fn in policies]


def reliability_error_analysis(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Does the system's own reliability tier predict error? Conditional accuracy per tier/flag."""
    by_tier: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        by_tier.setdefault(r["reliability"], []).append(r)
    tiers = {}
    for tier in RELIABILITY_ORDER:
        sub = [r for r in by_tier.get(tier, []) if r["truth_occ"] is not None]
        if sub:
            tiers[tier] = {
                "n": len(sub),
                "occupancy_accuracy": round(sum(1 for r in sub if r["occupancy"] == r["truth_occ"]) / len(sub), 4),
            }
    dis = [r for r in records if r["truth_occ"] is not None and r["disagree_radars"]]
    agr = [r for r in records if r["truth_occ"] is not None and not r["disagree_radars"]]
    return {
        "by_reliability_tier": tiers,
        "radar_disagreement": {
            "n": len(dis),
            "occupancy_accuracy": round(sum(1 for r in dis if r["occupancy"] == r["truth_occ"]) / max(len(dis), 1), 4),
        },
        "radar_agreement": {
            "n": len(agr),
            "occupancy_accuracy": round(sum(1 for r in agr if r["occupancy"] == r["truth_occ"]) / max(len(agr), 1), 4),
        },
    }


# ----------------------------------------------------------------------------- leakage-safe threshold

def leakage_safe_threshold_eval(records: List[Dict[str, Any]], grid=(0.6, 0.7, 0.8, 0.9, 0.95)) -> Dict[str, Any]:
    """Selects an occupancy-confidence threshold on two blocks, evaluates on the third; rotates.

    Selection criterion: highest accepted occupancy accuracy among policies keeping coverage >= 0.80
    (ties broken toward higher coverage). The held-out block is never used for selection.
    """
    blocks = sorted({r["block"] for r in records})
    rotations = []
    for held in blocks:
        train = [r for r in records if r["block"] != held and r["truth_occ"] is not None]
        test = [r for r in records if r["block"] == held and r["truth_occ"] is not None]
        best_tau, best_key = None, None
        for tau in grid:
            acc = [r for r in train if (r["occ_confidence"] or 0.0) >= tau]
            cov = len(acc) / max(len(train), 1)
            if cov < 0.80 or not acc:
                continue
            ac = sum(1 for r in acc if r["occupancy"] == r["truth_occ"]) / len(acc)
            key = (ac, cov)
            if best_key is None or key > best_key:
                best_key, best_tau = key, tau
        if best_tau is None:
            rotations.append({"held_out_block": held, "selected_tau": None})
            continue
        acc_t = [r for r in test if (r["occ_confidence"] or 0.0) >= best_tau]
        rotations.append({
            "held_out_block": held,
            "selected_tau": best_tau,
            "test_coverage": round(len(acc_t) / max(len(test), 1), 4),
            "test_accepted_occupancy_accuracy": round(
                sum(1 for r in acc_t if r["occupancy"] == r["truth_occ"]) / max(len(acc_t), 1), 4),
            "test_baseline_occupancy_accuracy": round(
                sum(1 for r in test if r["occupancy"] == r["truth_occ"]) / max(len(test), 1), 4),
        })
    valid = [r for r in rotations if r.get("selected_tau") is not None]
    return {
        "protocol": "Threshold selected on 2 blocks (accuracy at coverage >= 0.80), evaluated on the held-out block; rotated over all blocks",
        "rotations": rotations,
        "selected_taus": sorted({r["selected_tau"] for r in valid}),
        "mean_test_accepted_occupancy_accuracy": round(float(np.mean([r["test_accepted_occupancy_accuracy"] for r in valid])), 4) if valid else None,
        "mean_test_baseline_occupancy_accuracy": round(float(np.mean([r["test_baseline_occupancy_accuracy"] for r in valid])), 4) if valid else None,
    }


# ----------------------------------------------------------------------------- OOD & UNKNOWN path

def ood_confidence_check(app) -> Dict[str, Any]:
    """Blind-radar injection as an out-of-distribution probe: does confidence drop when a sensor lies?"""
    from phantom_benchmarks import failure_config
    out = {}
    for name, cfg in [("recorded", None), ("radar2_blind (OOD)", failure_config("radar2_blind"))]:
        recs = collect_decision_records(app, cfg)
        scored = [r for r in recs if r["truth_occ"] is not None and r["occ_confidence"] is not None]
        correct = [r["occ_confidence"] for r in scored if r["occupancy"] == r["truth_occ"]]
        wrong = [r["occ_confidence"] for r in scored if r["occupancy"] != r["truth_occ"]]
        out[name] = {
            "n": len(scored),
            "mean_occ_confidence_correct": round(float(np.mean(correct)), 4) if correct else None,
            "mean_occ_confidence_incorrect": round(float(np.mean(wrong)), 4) if wrong else None,
            "n_incorrect": len(wrong),
            "disagreement_rate": round(float(np.mean([r["disagree_radars"] for r in scored])), 4) if scored else None,
        }
    out["interpretation"] = (
        "If mean confidence on incorrect decisions stays high under OOD injection, the fusion is "
        "overconfident under degraded sensing: the any-radar union inherits the most confident "
        "expert's score rather than discounting for conflict."
    )
    return out


def demonstrate_unknown_path(app) -> Dict[str, Any]:
    """The only configuration that can escalate UNKNOWN: every occupancy expert unavailable at once."""
    recs = collect_decision_records(app, {"missing": ["radar1", "radar2", "csi1"], "csi_drop": 0.0, "blind": None})
    n_unknown = sum(1 for r in recs if r["label"] == "UNKNOWN")
    return {
        "configuration": "radar1 + radar2 + csi1 simultaneously missing (full sensor outage)",
        "windows": len(recs),
        "unknown_decisions": n_unknown,
        "unknown_rate": round(n_unknown / max(len(recs), 1), 4),
        "finding": ("UNKNOWN escalates if and only if all three occupancy experts are unavailable in the same "
                    "window. All seven fault types in the current suite keep at least one expert alive, so the "
                    "observed zero UNKNOWN rate is a structural property of the fusion hierarchy, not evidence "
                    "of calibrated confidence."),
    }


# ----------------------------------------------------------------------------- report

def run_uncertainty_report(app) -> Dict[str, Any]:
    records = collect_decision_records(app)
    static_records = [r for r in records if r["truth_cls"] is not None]
    return {
        "status": "OFFLINE_UNCERTAINTY_ANALYSIS",
        "provenance": "Recorded Phase 7 trials replayed through the adaptive fusion; no hardware, no fabrication",
        "n_windows": len(records),
        "n_static_windows": len(static_records),
        "unknown_investigation": demonstrate_unknown_path(app),
        "calibration_3class": calibration_table(records, "cls"),
        "calibration_occupancy": calibration_table(records, "occ"),
        "reliability_error_analysis": reliability_error_analysis(records),
        "selective_prediction": selective_prediction(records),
        "leakage_safe_threshold": leakage_safe_threshold_eval(records),
        "ood_confidence": ood_confidence_check(app),
    }
