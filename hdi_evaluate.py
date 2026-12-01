#!/usr/bin/env python3
"""phantom-hardware HDI Phase 16: evaluation metric definitions.

Pure functions over (truth, prediction) pairs and event-time lists. These
DEFINE the metrics the HDI report will use; they compute nothing about the
system until real pairs exist. Tests feed small simulated pair lists that
are marked simulated and never appear in any report.

Metric set (mission Phase 16): counting MAE + exact accuracy, activity
macro F1, seated/moving error, device detection P/R, zone accuracy,
device-motion F1, arrival/departure P/R, group-event latency, security
false-alarm rate, failure detection latency, recovery time. Confusion
matrices are produced as plain dicts (rendering lives in the report).
"""
import numpy as np

SCHEMA = "phantom-hdi-eval-metrics-v1"


def counting(truth, pred):
    """Occupant counting: MAE + exact-match accuracy."""
    t = np.asarray(truth, dtype=float)
    p = np.asarray(pred, dtype=float)
    assert t.shape == p.shape and t.ndim == 1
    return {"mae": round(float(np.abs(t - p).mean()), 4),
            "exact_accuracy": round(float((t == p).mean()), 4), "n": len(t)}


def macro_f1(truth, pred, labels):
    """Macro F1 over an explicit label set (activity, device-motion,
    failure kinds)."""
    t = np.asarray(truth)
    p = np.asarray(pred)
    assert t.shape == p.shape
    f1s = {}
    for lab in labels:
        tp = int(((t == lab) & (p == lab)).sum())
        fp = int(((t != lab) & (p == lab)).sum())
        fn = int(((t == lab) & (p != lab)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s[lab] = round(2 * prec * rec / (prec + rec)
                         if prec + rec else 0.0, 4)
    return {"macro_f1": round(float(np.mean(list(f1s.values()))), 4),
            "per_class": f1s, "n": len(t)}


def detection_pr(truth_binary, pred_binary):
    """Presence/security detection: precision, recall, false-alarm rate
    (FPR over negatives)."""
    t = np.asarray(truth_binary, dtype=bool)
    p = np.asarray(pred_binary, dtype=bool)
    tp = int((t & p).sum()); fp = int((~t & p).sum())
    fn = int((t & ~p).sum()); tn = int((~t & ~p).sum())
    return {"precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
            "false_alarm_rate": round(fp / (fp + tn), 4) if fp + tn else None,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def zone_accuracy(truth_zones, pred_zones):
    """Zone-level localization accuracy (zone labels only - the system never
    outputs coordinates, so there is no coordinate error to report)."""
    t = np.asarray(truth_zones)
    p = np.asarray(pred_zones)
    assert t.shape == p.shape
    return {"zone_accuracy": round(float((t == p).mean()), 4), "n": len(t)}


def event_pr_latency(truth_times, pred_times, match_window_s=5.0):
    """Event detection (arrivals/departures, failure onsets): greedy
    time-window matching -> P/R plus detection latency stats on matches."""
    truth_times = sorted(float(x) for x in truth_times)
    pred_times = sorted(float(x) for x in pred_times)
    used = set()
    lat = []
    for tt in truth_times:
        best, best_d = None, match_window_s
        for i, pt in enumerate(pred_times):
            if i in used:
                continue
            d = pt - tt
            if 0 <= d <= best_d:
                best, best_d = i, d
        if best is not None:
            used.add(best)
            lat.append(best_d)
    tp = len(lat)
    fp = len(pred_times) - tp
    fn = len(truth_times) - tp
    return {"precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
            "latency_s_mean": round(float(np.mean(lat)), 3) if lat else None,
            "latency_s_p90": round(float(np.percentile(lat, 90)), 3) if lat else None,
            "matched": tp, "missed": fn, "spurious": fp}


def recovery_times(onsets, recoveries, match_window_s=120.0):
    """Failure recovery: mean/max time from onset to recovery (matched)."""
    out = event_pr_latency(onsets, recoveries,
                           match_window_s=match_window_s)
    return {"recovery_s_mean": out["latency_s_mean"],
            "recovery_s_p90": out["latency_s_p90"],
            "recovered": out["matched"], "unrecovered": out["missed"]}


def degradation_curve(metric_by_n_links):
    """Robustness reporting helper: {n_links_present: metric} -> ordered
    curve with the drop vs full links. Input comes from evaluation runs;
    this only shapes it."""
    items = sorted(metric_by_n_links.items(), reverse=True)
    if not items:
        return {"curve": [], "drop_vs_full": None}
    full = items[0][1]
    return {"curve": [{"n_links": k, "metric": v} for k, v in items],
            "drop_vs_full": round(full - items[-1][1], 4)}
