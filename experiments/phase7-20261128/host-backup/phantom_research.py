"""Explicit four-way grouped research, modality baselines and opt-in simulation inference.

No automatic promotion. Test exposure is separately acknowledged after freezing.
"""
import argparse
from collections import Counter
import copy
import itertools
import json
from pathlib import Path
import time

import numpy as np

from csi_evaluation import (TemperatureCalibration, classification_metrics, recording_report,
                            select_threshold, validate_partition)
from phantom_fusion import Aligner, config_hash
from phantom_recording import encode, sha, validate_metadata, write_new, inspect_recording, review_entries
from phantom_train import (FROZEN, SEED, dataset, fit_model, load_checkpoint,
                           probabilities, predictions, save_checkpoint)

FAMILIES = ("rf", "cnn", "csi_rf", "radar_rf", "late_rf")
PARTS = ("train", "validation", "calibration", "test")


def build_index(root, mapping_path, output, exclude_incomplete=False):
    """Explicit room-profile mapping; no guesses from filenames or adjacent EMPTY."""
    mapping = json.loads(Path(mapping_path).read_text())
    items, excluded = [], []
    for document in sorted(Path(root).rglob("session.json")):
        folder = document.parent
        if not (folder/"manifest.json").exists() and exclude_incomplete:
            excluded.append(dict(path=str(folder.resolve()), reason="explicitly excluded incomplete recording",
                                 session_sha256=sha(document),
                                 journal_sha256=sha(folder/"events.jsonl") if (folder/"events.jsonl").exists() else None))
            continue
        data = inspect_recording(folder)
        meta = data["document"]["metadata"]
        if meta["empty_reference"]:
            continue
        bound = meta.get("reference_profile")
        if not bound and meta["room"] not in mapping:
            raise ValueError("Missing explicit room profile mapping: "+meta["room"])
        profile = Path(bound or mapping[meta["room"]]).resolve()
        if not profile.is_file():
            raise ValueError("Profile file missing")
        if bound and sha(profile) != meta["reference_profile_sha256"]:
            raise ValueError("Capture's bound profile changed")
        items.append(dict(path=str(folder.resolve()), profile=str(profile)))
    if not items:
        raise ValueError("No completed labeled non-reference recordings")
    write_new(output, dict(schema="phantom-training-index-v1", recordings=items, excluded_incomplete=excluded))


def metadata_rows(index):
    document = json.loads(Path(index).read_text())
    rows = []
    seen = set()
    for item in document["recordings"]:
        path = Path(item["path"]).resolve()
        if path in seen:
            raise ValueError("Duplicate recording source")
        seen.add(path)
        meta = json.loads((path/"session.json").read_text())["metadata"]
        reviews = review_entries(path)
        if reviews:
            meta.update(reviews[-1]["payload"]["after"])
        validate_metadata(meta)
        if meta["session"] in FROZEN:
            raise ValueError("Historical S05/S06 remain protected; reserve new six-stream test sessions")
        if "participants" not in meta or meta["activity"] == "UNLABELED" or meta["empty_reference"]:
            raise ValueError("Explicit participant roster and labeled non-reference recordings required")
        rows.append(dict(session_id=meta["session"], room=meta["room"], participants=meta["participants"],
                         recording_id=meta["recording"], source=str(path), label=meta["activity"],
                         start_t=0., end_t=1., profile=item["profile"]))
    return rows


def validate_split(rows, plan):
    axes = plan.get("group_by", [])
    if (plan.get("schema") != "phantom-grouped-split-v1" or not isinstance(axes, list)
            or "session" not in axes or not set(axes) <= {"session", "participant", "room"}
            or len(axes) != len(set(axes))):
        raise ValueError("Session separation is mandatory; participant/room axes must be explicit")
    if any(not isinstance(plan.get(p), list) or not plan[p] or len(set(plan[p])) != len(plan[p]) for p in PARTS):
        raise ValueError("Each partition needs unique explicit sessions")
    sessions = {r["session_id"] for r in rows}
    if set().union(*(set(plan[p]) for p in PARTS)) != sessions:
        raise ValueError("Plan must cover exactly the indexed sessions")
    parts = {p: [r for r in rows if r["session_id"] in plan[p]] for p in PARTS}
    if len(plan["train"]) < 2:
        raise ValueError("At least two training sessions required")
    if "S04" in sessions and plan["calibration"] != ["S04"]:
        raise ValueError("S04 is dedicated calibration only")
    for a, b in itertools.combinations(parts.values(), 2):
        validate_partition(a, b)
        if "room" in axes and {r["room"] for r in a} & {r["room"] for r in b}:
            raise ValueError("Room crosses partitions")
        if "participant" in axes and {p for r in a for p in r["participants"]} & {p for r in b for p in r["participants"]}:
            raise ValueError("Participant crosses partitions, including multi-person captures")
    return parts


def propose_split(index, output, group_by=("session", "participant", "room")):
    """Connected components prevent overlapping participant groups/rooms leaking."""
    rows = metadata_rows(index)
    sessions = sorted({r["session_id"] for r in rows})
    components = [{s} for s in sessions]
    links = []
    if "session" not in group_by or not set(group_by) <= {"session", "participant", "room"}:
        raise ValueError("Invalid grouping axes")
    for key in (k for k in ("room", "participants") if ("participant" if k == "participants" else k) in group_by):
        groups = {}
        for r in rows:
            for value in ([r[key]] if key == "room" else r[key]):
                groups.setdefault(value, set()).add(r["session_id"])
        links.extend(groups.values())
    for link in links:
        hit = [c for c in components if c & link]
        components = [c for c in components if not c & link]+[set().union(*hit)]
    components.sort(key=lambda c: sorted(c))
    if len(components) < 4:
        raise ValueError("Need >=4 independent grouping components; do not split first-day windows")
    if any("S04" in c for c in components):
        raise ValueError("Reserve S04 manually; automatic planning only handles new six-stream session IDs")
    plan = dict(schema="phantom-grouped-split-v1", group_by=list(group_by),
                train=sorted(set().union(*components[:-3])), validation=sorted(components[-3]),
                calibration=sorted(components[-2]), test=sorted(components[-1]), seed=SEED,
                index_sha256=sha(index))
    validate_split(rows, plan)
    write_new(output, plan)
    return plan


def feature_ranges(layout):
    offset, result = 0, []
    for sid, kind in layout:
        width = (56 if kind == "csi" else 3)*3+1
        result.append((sid, kind, list(range(offset, offset+width))))
        offset += width
    if offset != 537:
        raise ValueError("Unexpected fused feature schema")
    return result


def sliced(rows, indices):
    return [dict(r, features=r["features"][indices]) for r in rows]


def fit_family(family, train, validation, classes, trees, epochs):
    layout = train[0]["sensor_layout"]
    ranges = feature_ranges(layout)
    config = dict(trees=trees, leaf=4, depth=None)
    if family == "cnn":
        return fit_model("cnn", train, validation, classes, dict(epochs=epochs, lr=.001))
    if family == "rf":
        return fit_model("rf", train, validation, classes, config)
    if family in ("csi_rf", "radar_rf"):
        kind = "csi" if family == "csi_rf" else "mmwave"
        indices = [i for _, k, ix in ranges if k == kind for i in ix]
        model, diagnostics = fit_model("rf", sliced(train, indices), sliced(validation, indices), classes, config)
        return dict(model=model, indices=indices), diagnostics
    if family == "late_rf":
        models = {}
        for sid, _, indices in ranges:
            model, _ = fit_model("rf", sliced(train, indices), sliced(validation, indices), classes, config)
            models[sid] = dict(model=model, indices=indices)
        return models, {"fusion": "equal-weight arithmetic mean of six separately fitted sensors",
                        "attribution": "per-sensor predictions are not causal contributions"}
    raise ValueError("Unknown family")


def family_probabilities(model, family, rows, classes):
    if family in ("cnn", "rf"):
        return probabilities(model, family, rows, classes), None
    if family in ("csi_rf", "radar_rf"):
        return probabilities(model["model"], "rf", sliced(rows, model["indices"]), classes), None
    contributions = {sid: probabilities(part["model"], "rf", sliced(rows, part["indices"]), classes)
                     for sid, part in model.items()}
    return np.mean(list(contributions.values()), axis=0), contributions


def input_fingerprints(index):
    result = {}
    for r in metadata_rows(index):
        source = Path(r["source"])
        for name in ("session.json", "events.jsonl", "manifest.json", "capture.json", "review.jsonl"):
            if (source/name).exists():
                result[str(source/name)] = sha(source/name)
        profile = Path(r["profile"]).resolve()
        result[str(profile)] = sha(profile)
        ref = Path(json.loads(profile.read_text())["source"])
        for name in ("session.json", "events.jsonl", "manifest.json", "review.jsonl"):
            if (ref/name).exists():
                result[str(ref/name)] = sha(ref/name)
    return result


def freeze(index, split, output, trees=100, epochs=20):
    rows = metadata_rows(index)
    plan = json.loads(Path(split).read_text())
    validate_split(rows, plan)
    if plan["index_sha256"] != sha(index):
        raise ValueError("Index changed since split creation")
    code = {name: sha(Path(__file__).with_name(name)) for name in
            ("phantom_research.py", "phantom_train.py", "phantom_fusion.py", "phantom_recording.py", "csi_evaluation.py")}
    frozen = dict(schema="phantom-research-freeze-v1", index_sha256=sha(index), split_sha256=sha(split),
                  source_hashes=input_fingerprints(index), code=code,
                  families=list(FAMILIES), seed=SEED, deployable=False,
                  training_budget=dict(trees=trees, epochs=epochs))
    if type(trees) is not int or not 1 <= trees <= 2000 or type(epochs) is not int or not 1 <= epochs <= 1000:
        raise ValueError("Invalid frozen training budget")
    write_new(output, frozen)
    return frozen


def run(index, split, frozen_path, output, allow_test_exposure=False, trees=100, epochs=20):
    if allow_test_exposure is not True:
        raise ValueError("Explicit --allow-test-exposure required, including software fixtures")
    if type(trees) is not int or not 1 <= trees <= 2000 or type(epochs) is not int or not 1 <= epochs <= 1000:
        raise ValueError("Invalid training budget")
    plan = json.loads(Path(split).read_text())
    validate_split(metadata_rows(index), plan)
    frozen = json.loads(Path(frozen_path).read_text())
    if (frozen["index_sha256"] != sha(index) or frozen["split_sha256"] != sha(split)
            or frozen["source_hashes"] != input_fingerprints(index)
            or frozen["training_budget"] != dict(trees=trees, epochs=epochs)
            or any(sha(Path(__file__).with_name(n)) != h for n, h in frozen["code"].items())):
        raise ValueError("Frozen research inputs/code changed")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    # Exposure marker precedes raw-window extraction. All fixed families are reported,
    # never selected/promoted based on test outcomes.
    exposure = dict(freeze_sha256=sha(frozen_path), test_sessions=plan["test"],
                    trees=trees, epochs=epochs, mode="research-comparison", output=str(output.resolve()))
    write_new(Path(str(frozen_path)+".exposure.json"), exposure)
    write_new(output/"exposure.json", exposure)
    rows, provenance = dataset(index)
    parts = validate_split(rows, plan)
    classes = sorted({r["label"] for r in parts["train"]})
    if len(classes) < 2 or any({r["label"] for r in part if r["valid"]} != set(classes) for part in parts.values()):
        raise ValueError("Each partition requires quality-valid examples of every declared class")
    if any(r["sensor_layout"] != rows[0]["sensor_layout"] for r in rows):
        raise ValueError("Sensor order/semantics differs across recordings")
    # Firmware semantics are never pooled. Room references may differ by design.
    if len({r["cohort"] for r in rows}) != 1:
        raise ValueError("Firmware cohort mismatch")
    import platform
    import sklearn
    import torch
    write_new(output/"environment.json", dict(python=platform.python_version(), numpy=np.__version__,
              sklearn=sklearn.__version__, torch=torch.__version__, seed=SEED))
    reports = []
    for family in FAMILIES:
        start = time.perf_counter()
        model, diagnostics = fit_family(family, parts["train"], parts["validation"], classes, trees, epochs)
        cal_rows = parts["calibration"]
        cal_mask = np.array([r["valid"] for r in cal_rows])
        cp, _ = family_probabilities(model, family, cal_rows, classes)
        valid_cal = [r for r in cal_rows if r["valid"]]
        calibration = TemperatureCalibration().fit(cp[cal_mask], valid_cal, parts["train"]+parts["validation"], FROZEN)
        policy = select_threshold(calibration.transform(cp[cal_mask]), valid_cal, classes,
                    fit_rows=parts["train"]+parts["validation"], calibration_sessions=plan["calibration"],
                    frozen_test_sessions=FROZEN)
        threshold = policy["selected"]["threshold"] if policy["selected"] else None
        test = parts["test"]
        raw, sensor = family_probabilities(model, family, test, classes)
        scores = calibration.transform(raw)
        pred = predictions(scores, test, classes, threshold)
        checkpoint = output/family
        metadata = dict(classes=classes, input_shape=list(test[0]["tensor"].shape) if family == "cnn" else [537],
                        temperature=calibration.temperature, threshold=threshold, mode=provenance["mode"],
                        cohort=provenance["cohort"], sensor_layout=rows[0]["sensor_layout"],
                        partition={p: plan[p] for p in PARTS}, diagnostics=diagnostics,
                        group_by=plan["group_by"],
                        freeze_sha256=sha(frozen_path), provenance=provenance,
                        known_config_hashes=sorted({r["config_sha256"] for r in rows}), seed=SEED,
                        calibration_scope="dedicated calibration sessions, not certified physical confidence")
        save_checkpoint(checkpoint, model, family, metadata)
        restored, _ = load_checkpoint(checkpoint, trusted=True)
        parity = float(np.max(np.abs(family_probabilities(restored, family, test, classes)[0]-raw)))
        if parity > 1e-7:
            raise ValueError("Research checkpoint reload differs")
        times = []
        for _ in range(3):
            family_probabilities(model, family, test[:1], classes)
        for _ in range(20):
            began = time.perf_counter()
            family_probabilities(model, family, test[:1], classes)
            times.append((time.perf_counter()-began)*1000)
        report = dict(family=family, window_metrics=classification_metrics([r["label"] for r in test], pred, classes),
                      **recording_report(test, pred, classes, repetitions=0),
                      threshold=threshold, temperature=calibration.temperature, threshold_policy=policy,
                      reload_max_abs_difference=parity, elapsed_s=time.perf_counter()-start,
                      latency_median_ms=float(np.median(times)), latency_p95_ms=float(np.percentile(times, 95)),
                      latency_scope="precomputed one-window input; excludes acquisition, normalization and plotting",
                      sensor_predictions_available=sensor is not None)
        reports.append(report)
    result = dict(software_fixture_only=provenance["mode"] == "SIMULATION", physical_accuracy_claim=False,
                  deployable=False, classes=classes, partitions={k: len(v) for k, v in parts.items()}, reports=reports,
                  group_by=plan["group_by"],
                  room_scope=("held-out room with its own approved prior EMPTY reference, not zero-shot"
                              if "room" in plan["group_by"] else "Room overlap permitted: not cross-room evidence"),
                  participant_scope=("Disjoint participant rosters" if "participant" in plan["group_by"]
                                     else "Participant overlap permitted: not cross-person evidence"),
                  selection="all prespecified families reported; no model promotion or selection on test")
    write_new(output/"results.json", result)
    write_new(output/"manifest.json", {str(p.relative_to(output)): sha(p) for p in output.rglob("*") if p.is_file()})
    return result


class ResearchPredictor:
    def __init__(self, checkpoint, trusted=False):
        self.model, self.meta = load_checkpoint(checkpoint, trusted=trusted)
        if self.meta["family"] not in FAMILIES or "sensor_layout" not in self.meta:
            raise ValueError("A Phase 5 research checkpoint is required")
        self.calibration = TemperatureCalibration()
        self.calibration.classes = self.meta["classes"]
        self.calibration.temperature = self.meta["temperature"]

    def infer(self, config, metadata, profile, buffers, now_ns, health):
        unknown = dict(label="UNKNOWN", confidence=None, probabilities=None, sensor_contributions=None)
        try:
            if metadata["mode"] != "SIMULATION" or self.meta["mode"] != "SIMULATION":
                raise ValueError("Research inference is SIMULATION only; live deployment remains unapproved")
            if (metadata["cohort"] != self.meta["cohort"] or
                    [list((s["id"], s["kind"])) for s in config["sensors"]] != self.meta["sensor_layout"] or
                    config_hash(config) not in self.meta["known_config_hashes"]):
                raise ValueError("Checkpoint cohort/sensor configuration mismatch")
            if not all(h["valid"] for h in health.values()):
                raise ValueError("Acquisition health failed")
            aligner = Aligner(config, metadata, profile)
            for buffer in buffers.values():
                for p in buffer:
                    if now_ns-13_000_000_000 <= p["host_ns"] < now_ns:
                        aligner.add(p)
            snap = aligner.snapshot(now_ns)
            if not snap["valid"]:
                raise ValueError("Reference/alignment quality failed")
            row = dict(features=snap["features"], tensor=snap["tensor"])
            p, components = family_probabilities(self.model, self.meta["family"], [row], self.meta["classes"])
            scores = self.calibration.transform(p)[0]
            threshold = self.meta["threshold"]
            label = self.meta["classes"][int(scores.argmax())] if threshold is not None and scores.max() >= threshold else "UNKNOWN"
            return dict(label=label, confidence=float(scores.max()), probabilities=scores.tolist(),
                        classes=self.meta["classes"], reason="SIMULATION research scores, not physical accuracy",
                        sensor_contributions={s: dict(probabilities=v[0].tolist(), calibrated=False,
                        interpretation="standalone sensor model scores, not causal attribution") for s, v in components.items()} if components else None)
        except (ValueError, KeyError, TypeError) as exc:
            return dict(unknown, reason=str(exc))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    idx = sub.add_parser("index")
    idx.add_argument("root", type=Path)
    idx.add_argument("profiles", type=Path, help="JSON object mapping each room ID to an approved profile path")
    idx.add_argument("output", type=Path)
    idx.add_argument("--exclude-incomplete", action="store_true", help="Audit exclusions in index; never delete or repair")
    plan = sub.add_parser("plan")
    plan.add_argument("index", type=Path)
    plan.add_argument("output", type=Path)
    plan.add_argument("--group-by", nargs="+", choices=["session", "participant", "room"],
                      default=["session", "participant", "room"])
    f = sub.add_parser("freeze")
    f.add_argument("index", type=Path)
    f.add_argument("split", type=Path)
    f.add_argument("output", type=Path)
    f.add_argument("--trees", type=int, default=100)
    f.add_argument("--epochs", type=int, default=20)
    r = sub.add_parser("run")
    for name in ("index", "split", "freeze", "output"):
        r.add_argument(name, type=Path)
    r.add_argument("--allow-test-exposure", action="store_true")
    r.add_argument("--trees", type=int, default=100)
    r.add_argument("--epochs", type=int, default=20)
    args = p.parse_args()
    if args.command == "index":
        build_index(args.root, args.profiles, args.output, args.exclude_incomplete)
        result = {"index": str(args.output)}
    elif args.command == "plan":
        result = propose_split(args.index, args.output, args.group_by)
    elif args.command == "freeze":
        result = freeze(args.index, args.split, args.output, args.trees, args.epochs)
    else:
        result = run(args.index, args.split, args.freeze, args.output, args.allow_test_exposure, args.trees, args.epochs)
    print(encode(result))


if __name__ == "__main__":
    main()
