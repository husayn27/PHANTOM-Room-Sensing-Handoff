"""Cycle-3 fusion quality study (fusionq-01): probability calibration + advisory indicators.

ADVISORY ONLY. This module fits an isotonic probability calibrator mapping the deployed
CSI model's raw p_occupied to a calibrated probability, fitted ONLY on out-of-fold
training-fold predictions from the legacy labeled 5 Hz session (the same inner
leave-one-block-out protocol as corr-01; held-out windows are never scored). The
deployed fusion, decision routing, labels, occupancy and fusion weights are unchanged:
the calibrated value is surfaced as `p_occupied_calibrated` on the Wi-Fi path plus a
`fusion_quality` state block, both explicitly advisory.

Pure-numpy calibrator (fit/predict/artifact round-trip) plus the offline study driver
and the live rolling-disagreement statistics helper used by phantom_app.
"""
import json
import math
import time
from pathlib import Path

import numpy as np

SCHEMA = "phantom-fusionq-calibrator-v1"
ARTIFACT_NAME = "calibrator.json"
DEFAULT_ARTIFACT = (Path(__file__).resolve().parent / "experiments" / "wifi-research" /
                    "20261130-fusionq-01" / ARTIFACT_NAME)
ADVISORY_NOTE = (
    "ADVISORY / EXPERIMENTAL: the deployed adaptive fusion and all decision paths are "
    "unchanged. The calibrated probability and these quality indicators never re-route "
    "decisions, labels, occupancy or fusion weights; they are calibration and monitoring "
    "displays only."
)


# --------------------------------------------------------------------- calibrator

def _pava(x, y, w):
    """Pool-adjacent-violators for a nondecreasing fit, weighted. Returns block means."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    order = np.argsort(x, kind="stable")
    x, y, w = x[order], y[order], w[order]
    xs, ys, ws = [x[0]], [y[0]*w[0]], [w[0]]
    for xi, yi, wi in zip(x[1:], y[1:], w[1:]):
        xs.append(xi)
        ys.append(yi*wi)
        ws.append(wi)
        while len(ys) > 1 and ys[-2]/ws[-2] > ys[-1]/ws[-1]:
            ys[-2] += ys[-1]
            ws[-2] += ws[-1]
            xs[-2] = xs[-1]  # right edge of merged block
            del ys[-1], ws[-1], xs[-1]
    means = [yy/ww for yy, ww in zip(ys, ws)]
    return np.array(xs), np.clip(np.array(means), 0., 1.)


def fit(p_raw, y, min_unique=2):
    """Fit an isotonic calibrator raw p -> calibrated p. Falls back to Platt scaling
    (logistic) when isotonic is degenerate (fewer than `min_unique` distinct raw values)."""
    p = np.clip(np.asarray(p_raw, dtype=float), 0., 1.)
    y = np.asarray(y, dtype=float)
    if len(p) == 0:
        raise ValueError("Cannot fit a calibrator on zero samples")
    if len(np.unique(p)) >= min_unique:
        # One observation per unique raw value keeps the isotonic knots compact.
        ux, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
        frac = np.bincount(inv, weights=y)/cnt
        xk, yk = _pava(ux, frac, cnt.astype(float))
        # Enforce nondecreasing monotone after clipping (PAVA output already is).
        yk = np.maximum.accumulate(yk)
        return dict(schema=SCHEMA, method="isotonic", n=int(len(p)),
                    x_knots=[float(v) for v in xk], y_knots=[float(v) for v in yk])
    # Degenerate isotonic fallback: Platt logistic fit via simple Newton iterations.
    z = np.clip(p, 1e-6, 1-1e-6)
    logit = np.log(z/(1-z))
    a, b = 0., 0.
    pos = y.mean()
    for _ in range(50):
        q = 1/(1+np.exp(-(a*logit+b)))
        g1 = float(np.sum((y-q)*logit))
        g0 = float(np.sum(y-q))
        h11 = float(np.sum(q*(1-q)*logit*logit))+1e-9
        h00 = float(np.sum(q*(1-q)))+1e-9
        h10 = float(np.sum(q*(1-q)*logit))
        det = h11*h00-h10*h10
        if abs(det) < 1e-12:
            break
        a += (h00*g1-h10*g0)/det
        b += (h11*g0-h10*g1)/det
        if abs(g1)+abs(g0) < 1e-8:
            break
    if not (math.isfinite(a) and math.isfinite(b)):
        a, b = 0., float(np.log(max(pos, 1e-6)/max(1-pos, 1e-6)))
    return dict(schema=SCHEMA, method="platt", n=int(len(p)), a=float(a), b=float(b),
                base_rate=float(pos))


def predict(cal, p_raw):
    """Calibrated probability for raw p in [0,1]; always returns [0,1]."""
    p = np.asarray(p_raw, dtype=float)
    if cal["method"] == "isotonic":
        x = np.asarray(cal["x_knots"], dtype=float)
        y = np.asarray(cal["y_knots"], dtype=float)
        out = np.interp(np.clip(p, x[0], x[-1]), x, y)
    else:
        z = np.clip(p, 1e-6, 1-1e-6)
        out = 1/(1+np.exp(-(cal["a"]*np.log(z/(1-z))+cal["b"])))
    return np.clip(out, 0., 1.)


def predict_scalar(cal, p_raw):
    """None-safe scalar wrapper for the live path."""
    if cal is None or p_raw is None:
        return None
    return float(predict(cal, float(p_raw)))


def save(cal, path, metadata=None):
    payload = dict(cal)
    if metadata:
        payload["metadata"] = metadata
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    return path


def load(path):
    """Graceful artifact load: returns (calibrator, metadata) or (None, status-dict)."""
    path = Path(path)
    if not path.is_file():
        return None, dict(status="missing", path=str(path),
                          reason="Calibrator artifact not found; run phantom_fusionq.py")
    try:
        payload = json.loads(path.read_text())
        if payload.get("schema") != SCHEMA:
            raise ValueError(f"Unknown schema {payload.get('schema')!r}")
        cal = {k: v for k, v in payload.items() if k != "metadata"}
        # Smoke-check the mapping before trusting it live.
        probe = predict(cal, [0., .5, 1.])
        if not (np.all(np.diff(probe) >= -1e-12) and np.all((probe >= 0) & (probe <= 1))):
            raise ValueError("Calibrator failed monotonicity/range smoke check")
        meta = dict(payload.get("metadata") or {})
        meta.update(status="loaded", path=str(path), method=cal["method"], n=cal.get("n"))
        return cal, meta
    except Exception as exc:
        return None, dict(status="missing", path=str(path),
                          reason=f"Unreadable calibrator artifact: {type(exc).__name__}: {exc}")


# ------------------------------------------------------- live rolling quality block

def rolling_disagreement_stats(decision_history, now_ns=None, window_s=1800.,
                               low_confidence=0.5):
    """Trailing-window disagreement stats from decision_history rows (advisory only).

    Counts rows where any modality pair disagreed, plus the fraction of those rows whose
    Wi-Fi raw confidence fell below `low_confidence` (fusion-01 found every live
    disagreement the deployed CSI model lost had raw confidence <= 0.71).
    """
    rows = list(decision_history)
    if not rows:
        return dict(window_s=float(window_s), decisions=0, disagreements=0,
                    disagreement_rate=None, low_confidence_fraction=None,
                    low_confidence_threshold=float(low_confidence))
    now = now_ns if now_ns is not None else rows[-1]["t"]
    lo = now-window_s*1e9
    recent = [r for r in rows if r["t"] >= lo]
    disag = [r for r in recent if r.get("disagreement")]
    low = [r for r in disag
           if (r.get("wifi") or {}).get("confidence") is not None
           and r["wifi"]["confidence"] < low_confidence]
    return dict(window_s=float(window_s), decisions=len(recent), disagreements=len(disag),
                disagreement_rate=(len(disag)/len(recent)) if recent else None,
                low_confidence_fraction=(len(low)/len(disag)) if disag else None,
                low_confidence_threshold=float(low_confidence))


# --------------------------------------------------------------------- study driver

def run(recordings, deployment, out, n_bins=5):
    """Fit the calibrator on out-of-fold TRAINING-fold predictions only (corr-01 protocol)."""
    import phantom_corr_study as CS
    import phantom_wifi_improve as I

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    ws = I.load_workspace(recordings, deployment)

    ps, ys = [], []
    for held in ws["blocks"]:
        p_dep, y, _ = I.inner_lobo_probs(ws, held)
        ps.append(1-p_dep[:, 0])
        ys.append(y != 0)
    p_raw = np.concatenate(ps)
    y_occ = np.concatenate(ys)

    cal = fit(p_raw, y_occ)
    p_cal = predict(cal, p_raw)
    raw_tab = CS.calibration_table(p_raw, y_occ, n_bins)
    cal_tab = CS.calibration_table(p_cal, y_occ, n_bins)

    corr01_path = Path("experiments/wifi-research/20261130-corr-01/results.json")
    corr01 = json.loads(corr01_path.read_text())["calibration"] if corr01_path.is_file() else None

    results = dict(
        schema="phantom-fusionq-study-v1", status="ADVISORY_EXPERIMENTAL",
        advisory_note=ADVISORY_NOTE,
        caveat=("Same within-session limits as corr-01: one labeled session (legacy 5 Hz Phase 7, "
                "414 inner-LOBO training-fold windows from 9 trials, one room, one participant). "
                "Calibrator fitted only on out-of-fold training-fold predictions; held-out windows "
                "never scored. The calibrated ECE is in-sample on the fitting predictions "
                "(optimistic); the deployed fusion is unchanged."),
        method=cal["method"], n=int(cal["n"]),
        source_study="experiments/wifi-research/20261130-corr-01",
        corr01_reference_ece=(None if corr01 is None else {
            "corr_only_rf": corr01["corr_only_rf"]["expected_calibration_error"],
            "deployed_features_rf": corr01["deployed_features_rf"]["expected_calibration_error"],
        }),
        raw=raw_tab, calibrated=cal_tab,
        elapsed_s=round(time.time()-started, 2),
    )
    (out/"results.json").write_text(json.dumps(results, indent=2))
    save(cal, out/ARTIFACT_NAME, metadata=dict(
        n=int(cal["n"]), fitted=str(time.strftime("%Y-%m-%d")),
        source_study="20261130-corr-01",
        training_fold_ece_raw=raw_tab["expected_calibration_error"],
        training_fold_ece_calibrated=cal_tab["expected_calibration_error"],
        scope="training folds only (inner leave-one-block-out out-of-fold predictions)"))
    (out/"REPORT.md").write_text(_report(results))
    print(json.dumps(dict(raw_ece=raw_tab["expected_calibration_error"],
                          calibrated_ece=cal_tab["expected_calibration_error"],
                          method=cal["method"], n=cal["n"]), indent=2))
    return results


def _report(r):
    def table(tab):
        lines = ["| bin | n | mean pred | frac occupied |", "| --- | --- | --- | --- |"]
        for b in tab["bins"]:
            mp = "—" if b["mean_pred"] is None else f"{b['mean_pred']:.3f}"
            fo = "—" if b["frac_occupied"] is None else f"{b['frac_occupied']:.3f}"
            lines.append(f"| [{b['lo']:.1f}, {b['hi']:.1f}] | {b['n']} | {mp} | {fo} |")
        return "\n".join(lines)
    ref = r["corr01_reference_ece"] or {}
    return f"""# fusionq-01 — deployed CSI probability calibrator + advisory fusion quality indicators

Status: {r["status"]}. {r["advisory_note"]}

## Protocol

- Source probabilities: deployed-features Random Forest (`I.inner_lobo_probs`), pooled
  out-of-fold inner leave-one-block-out predictions on TRAINING folds only, identical
  protocol to corr-01's calibration study. Held-out windows were never scored.
- Calibrator: {r["method"]} mapping raw p_occupied -> calibrated p, n={r["n"]}
  training-fold predictions from the legacy labeled 5 Hz session.

## Calibration on training folds (ECE, 5 uniform bins)

| model | ECE |
| --- | --- |
| deployed raw p_occupied | {r["raw"]["expected_calibration_error"]:.4f} |
| deployed calibrated (this calibrator) | {r["calibrated"]["expected_calibration_error"]:.4f} |
| corr-01 reference: corr_only_rf | {ref.get("corr_only_rf", float("nan")):.4f} |
| corr-01 reference: deployed_features_rf | {ref.get("deployed_features_rf", float("nan")):.4f} |

The calibrated ECE is in-sample on the fitting predictions (optimistic); treat it as a
sanity check that the map is learnable, not as an honest generalization estimate.

### Raw reliability table
{table(r["raw"])}

### Calibrated reliability table
{table(r["calibrated"])}

## Deployment (advisory only)

- `calibrator.json` is loaded by `phantom_app.py` if present (graceful absence otherwise).
- The Wi-Fi comparison path gains `p_occupied_calibrated`; decisions, labels, occupancy
  and fusion weights are bit-identical with and without the artifact.
- The workspace gains a `fusion_quality` state block (calibrator status, corr-01
  reference ECEs, trailing 30-minute disagreement stats) labeled ADVISORY / EXPERIMENTAL.

## Caveats

{r["caveat"]}
"""


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recordings", type=Path, default=Path("recordings/phase7/P7-S01"))
    p.add_argument("--deployment", type=Path, default=Path("experiments/phase8-adaptive-20261128/run-01"))
    p.add_argument("--output", type=Path, default=DEFAULT_ARTIFACT.parent)
    p.add_argument("--bins", type=int, default=5)
    a = p.parse_args()
    run(a.recordings, a.deployment, a.output, a.bins)
