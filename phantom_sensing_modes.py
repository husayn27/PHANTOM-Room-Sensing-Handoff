"""Sensing-mode registry for the PHANTOM Studio Wi-Fi Intelligence workspace.

Modes describe which sensor stack a Studio workspace emphasizes. Every metric
shown in the UI is resolved from a results file on disk at request time; no
number is hardcoded here or in the UI. If a results file (or a field inside
it) is missing, the evidence entry reports the file as missing instead of
inventing a value.

Switching modes is advisory/display-scoped only: it never re-routes the live
prediction pipeline (see phantom_app.UnifiedApp.action "sensing_mode").
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

STATUSES = ("validated", "experimental", "not-measured")

RUN03 = "experiments/wifi-research/20261129-run-03/results.json"
CROSSROOM = "experiments/wifi-research/20261130-crossroom-01/results.json"
PHASE8 = "experiments/phase8-adaptive-20261128/run-01/results.json"

ADVISORY_NOTE = (
    "Sensing-mode selection is advisory and display-scoped: it changes which "
    "panel and metrics the workspace emphasizes. It does NOT re-route the "
    "live prediction pipeline, which continues to run the deployed fusion."
)

DEFAULT_MODE = "multimodal"

SELECTION_FILE = "sensing-mode.json"


def _ev(source, metric, path):
    """Evidence spec: a metric resolved from `path` inside the JSON at `source`."""
    return {"source_path": source, "metric": metric, "path": path}


REGISTRY = {
    "multimodal": {
        "display_name": "Full Fusion (radar + Wi-Fi CSI + aux)",
        "sensors": ["radar1", "radar2", "wifi-csi", "adxl345", "temt6000"],
        "status": "validated",
        "notes": (
            "Deployed fusion stack. The strongest independently checked number on disk is the "
            "deployed RF baseline measured in the run-03 capability study; the full-fusion "
            "engine study (phase8 run-01) is exploratory within-session, not independently "
            "validated. Bedroom performance is not measured."
        ),
        "evidence": [
            _ev(RUN03, "deployed_fusion_macro_f1_P7", "cv.rf_deployed.macro_f1"),
            _ev(RUN03, "deployed_fusion_macro_f1_ci95_P7", "cv.rf_deployed.macro_f1_ci95"),
            _ev(PHASE8, "phase8_engine_status", "status"),
        ],
    },
    "radar": {
        "display_name": "Radar Fusion (deployed RF baseline)",
        "sensors": ["radar1", "radar2"],
        "status": "validated",
        "notes": (
            "Deployed radar-side random forest, evaluated as the baseline of the run-03 "
            "capability study on P7 (single room, single participant, cluster bootstrap). "
            "Not validated in the bedroom."
        ),
        "evidence": [
            _ev(RUN03, "deployed_rf_macro_f1_P7", "cv.rf_deployed.macro_f1"),
            _ev(RUN03, "deployed_rf_macro_f1_ci95_P7", "cv.rf_deployed.macro_f1_ci95"),
            _ev(RUN03, "deployed_rf_occupancy_false_empty_rate", "cv.rf_deployed.occupancy_false_empty_rate"),
        ],
    },
    "wifi": {
        "display_name": "Wi-Fi CSI Only",
        "sensors": ["wifi-csi"],
        "status": "experimental",
        "notes": (
            "CSI-only candidates did not meet the pre-registered adoption rule; verdict is "
            "KEEP_DEPLOYED_RF. Per-session normalization helps on the external Nov-18 cohort "
            "but is not pre-registered. Cross-room thresholds do not transfer."
        ),
        "evidence": [
            _ev(RUN03, "capability_verdict", "promotion.verdict"),
            _ev(RUN03, "preregistered_min_macro_f1_gain", "promotion_rule.min_macro_f1_gain"),
            _ev(RUN03, "external_unadapted_deployed_macro_f1", "external.variants.unadapted.rf_deployed.macro_f1"),
            _ev(RUN03, "external_session_normalized_logistic_macro_f1", "external.variants.session_robust.logistic_new.macro_f1"),
            _ev(RUN03, "external_session_normalized_logistic_occupancy_fpr", "external.variants.session_robust.logistic_new.occupancy_fpr"),
            _ev(CROSSROOM, "bedroom_labeled_accuracy", "headline.labeled_crossroom_accuracy"),
        ],
    },
    "wifi-bedroom": {
        "display_name": "Wi-Fi CSI Only · Bedroom",
        "sensors": ["wifi-csi"],
        "status": "not-measured",
        "notes": (
            "Bedroom recordings are unlabeled, so labeled cross-room accuracy is not measured. "
            "A large distribution shift is measured between rooms; thresholds trained in the "
            "original room do not transfer."
        ),
        "evidence": [
            _ev(CROSSROOM, "bedroom_labeled_accuracy", "headline.labeled_crossroom_accuracy"),
            _ev(CROSSROOM, "median_abs_standardized_shift", "shift.summary.median_abs_standardized_shift"),
            _ev(CROSSROOM, "crossroom_study_status", "status"),
        ],
    },
}


def _resolve(base, spec):
    """Resolves one evidence spec against the filesystem. Never fabricates values."""
    entry = dict(spec)
    source = Path(base) / spec["source_path"]
    if not source.is_file():
        entry["value"] = None
        entry["missing"] = True
        entry["detail"] = f"Results file not found: {spec['source_path']}"
        return entry
    try:
        data = json.loads(source.read_text())
        node = data
        for key in spec["path"].split("."):
            node = node[int(key)] if isinstance(node, list) else node[key]
    except Exception as exc:
        entry["value"] = None
        entry["missing"] = True
        entry["detail"] = f"Unresolved {spec['path']} in {spec['source_path']}: {type(exc).__name__}"
        return entry
    entry["value"] = node
    entry["missing"] = False
    return entry


def load_registry(base=HERE):
    """Returns the registry serialized with evidence resolved from disk at call time."""
    return {
        mode_id: {
            "id": mode_id,
            "display_name": spec["display_name"],
            "sensors": list(spec["sensors"]),
            "status": spec["status"],
            "notes": spec["notes"],
            "evidence": [_resolve(base, ev) for ev in spec["evidence"]],
        }
        for mode_id, spec in REGISTRY.items()
    }


def selection_path(data_dir):
    return Path(data_dir) / SELECTION_FILE if data_dir else None


def load_selection(data_dir):
    """Reads the persisted active mode; falls back to DEFAULT_MODE on any problem."""
    path = selection_path(data_dir)
    if path and path.is_file():
        try:
            mode = json.loads(path.read_text()).get("active")
            if mode in REGISTRY:
                return mode
        except Exception:
            pass
    return DEFAULT_MODE


def save_selection(data_dir, mode):
    """Persists the active mode next to the Studio data dir. Raises for unknown modes."""
    if mode not in REGISTRY:
        raise ValueError(f"Unknown sensing mode {mode!r}; expected one of {sorted(REGISTRY)}")
    path = selection_path(data_dir)
    if path is None:
        raise ValueError("No Studio data dir; selection is kept in memory only")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"active": mode, "scope": ADVISORY_NOTE}, indent=2))
    return path
