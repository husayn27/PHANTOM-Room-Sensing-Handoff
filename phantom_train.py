"""Offline nested session/room research. Never installs or promotes a checkpoint."""
import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import itertools
import json
from pathlib import Path
import platform
import time

import numpy as np

from csi_evaluation import (TemperatureCalibration, classification_metrics, probability_metrics,
                            recording_report, select_threshold, validate_partition)
from phantom_fusion import Aligner, load_profile
from phantom_recording import encode, inspect_recording, review_entries, sha, write_new

FROZEN = ("S05", "S06")
RESERVED_CALIBRATION = "S04"
SEED = 1729


def dataset(index_path, window_s=4., hop_s=1.):
    if window_s not in (2., 4., 8., 12.) or not 0 < hop_s <= window_s:
        raise ValueError("Invalid window/hop")
    index = json.loads(Path(index_path).read_text())
    records, seen, modes, cohorts, sessions, provenance = [], set(), set(), set(), {}, []
    # Metadata-only guard runs for the entire index before any raw stream is read.
    for item in index["recordings"]:
        source = Path(item["path"]).resolve()
        meta = json.loads((source / "session.json").read_text())["metadata"]
        if meta["session"] in FROZEN:
            raise ValueError("Frozen S05/S06 are not research inputs")
        key = (meta["session"], meta["recording"])
        if key in seen or source in {r[0] for r in records} or meta["empty_reference"]:
            raise ValueError("Duplicate recording/source or reference supplied as training truth")
        seen.add(key)
        modes.add(meta["mode"])
        cohorts.add(meta["cohort"])
        if meta["session"] in sessions and sessions[meta["session"]] != meta["room"]:
            raise ValueError("Session spans rooms")
        sessions[meta["session"]] = meta["room"]
        records.append((source, item["profile"]))
    if len(modes) != 1 or len(cohorts) != 1:
        raise ValueError("Cannot pool simulation/live or firmware cohorts")
    rows = []
    for source, profile_path in records:
        data = inspect_recording(source)
        meta = dict(data["document"]["metadata"])
        reviews = review_entries(source)
        if reviews:
            meta.update(reviews[-1]["payload"]["after"])
        if meta["activity"] == "UNLABELED":
            raise ValueError("Unlabeled recording excluded; do not fabricate truth")
        profile = load_profile(profile_path)
        if meta.get("reference_profile_sha256") and sha(profile_path) != meta["reference_profile_sha256"]:
            raise ValueError("Index substituted the capture's explicitly bound reference profile")
        aligner = Aligner(data["document"]["config"], meta, profile, window_s=window_s)
        packets = sorted(data["packets"], key=lambda p: p["host_ns"])
        if not packets:
            raise ValueError("No accepted packets")
        events = sorted([e["payload"] for e in data["entries"] if e["kind"] == "connection"],
                        key=lambda e: e["host_ns"])
        guard = meta.get("guard_s", 2. if meta["mode"] == "LIVE" else 0.)
        if meta.get("protocol"):
            bounds = data["capture_bounds"]
            if not bounds:
                raise ValueError("Missing guided capture bounds")
            start, stop = bounds["start_ns"]/1e9+guard, bounds["end_ns"]/1e9-guard
            for sensor in data["document"]["config"]["sensors"]:
                stream = [p for p in packets if p["sensor"] == sensor["id"]]
                if (not stream or len(stream) < .75*meta["duration_s"]*sensor["rate_hz"]
                        or stream[0]["host_ns"]-bounds["start_ns"] > 1e9
                        or bounds["end_ns"]-stream[-1]["host_ns"] > 1e9):
                    raise ValueError("Guided capture has incomplete sensor coverage")
        else:
            start, stop = packets[0]["host_ns"]/1e9+guard, packets[-1]["host_ns"]/1e9-guard
        # Include trailing incomplete coverage, but never make windows across recordings.
        cursor = event_cursor = 0
        stop_limit = stop if meta.get("protocol") else stop+1/data["document"]["config"]["sensors"][0]["rate_hz"]
        for end in np.arange(start+window_s, stop_limit+1e-7, hop_s):
            end_ns = round(float(end)*1e9)
            while cursor < len(packets) and packets[cursor]["host_ns"] < end_ns:
                aligner.add(packets[cursor])
                cursor += 1
            while event_cursor < len(events) and events[event_cursor]["host_ns"] <= end_ns:
                aligner.connection(events[event_cursor])
                event_cursor += 1
            snap = aligner.snapshot(end_ns)
            rows.append(dict(session_id=meta["session"], room=meta["room"], recording_id=meta["recording"],
                source=str(source), label=meta["activity"], count=meta["count"], start_t=end-window_s,
                end_t=float(end), valid=snap["valid"], features=snap["features"], tensor=snap["tensor"],
                health=snap["health"], profile_sha256=sha(profile_path)))
            rows[-1].update(participants=meta.get("participants"), scenario=meta.get("scenario"),
                            sensor_layout=[(s["id"], s["kind"]) for s in data["document"]["config"]["sensors"]],
                            config_sha256=profile["config_sha256"], cohort=meta["cohort"], mode=meta["mode"])
        provenance.append(dict(source=str(source), manifest_sha256=sha(source/"manifest.json"),
                               profile_sha256=sha(profile_path), review_head=reviews[-1]["sha256"] if reviews else None))
    if not rows:
        raise ValueError("No windows")
    return rows, dict(index_sha256=sha(index_path), sources=provenance, mode=next(iter(modes)),
                      cohort=next(iter(cohorts)), window_s=window_s, hop_s=hop_s,
                      normalization="explicit-room-median-mad-v1")


def partitions(rows, grouping):
    if grouping not in ("session_id", "room"):
        raise ValueError("Use whole-session or whole-room splits")
    reserved = [r for r in rows if r["session_id"] == RESERVED_CALIBRATION]
    groups = sorted({r[grouping] for r in rows if r["session_id"] != RESERVED_CALIBRATION})
    for group in groups:
        held = [r for r in rows if r[grouping] == group and r["session_id"] != RESERVED_CALIBRATION]
        remaining = [r for r in rows if r[grouping] != group and r["session_id"] != RESERVED_CALIBRATION]
        available = sorted({r["session_id"] for r in remaining})
        if reserved:
            if any(r[grouping] == group for r in reserved):
                continue  # A room containing dedicated calibration cannot be a held-out room.
            cal = reserved
        else:
            if len(available) < 4:
                raise ValueError("Need >=2 fit sessions plus distinct tune/calibration/assessment sessions")
            cal_session = available.pop()
            cal = [r for r in remaining if r["session_id"] == cal_session]
        if len(available) < 3:
            raise ValueError("Need >=2 fit sessions and a distinct tuning session")
        tune_session = available.pop()
        tune = [r for r in remaining if r["session_id"] == tune_session]
        fit = [r for r in remaining if r["session_id"] in available]
        parts = dict(fit=fit, tune=tune, calibration=cal, assessment=held)
        for a, b in itertools.combinations(parts.values(), 2):
            validate_partition(a, b)
        if grouping == "room" and any(r["room"] == group for r in fit+tune+cal):
            raise ValueError("Held-out room leaked")
        if any(r["session_id"] in (*FROZEN, RESERVED_CALIBRATION) for r in fit+tune+held):
            raise ValueError("Reserved calibration/final session leaked")
        classes = {r["label"] for r in rows}
        if any({r["label"] for r in part if r["valid"]} != classes for part in (fit, tune, cal)):
            raise ValueError("Each fit/tune/calibration partition needs valid windows of every class")
        yield group, parts


def matrix(rows, family):
    if family == "cnn":
        return np.stack([r["tensor"] for r in rows]).astype(np.float32)
    base = np.stack([r["features"] for r in rows])
    if family == "rf":
        return base
    if family != "temporal_rf":
        raise ValueError("Unknown model family")
    output = np.zeros((len(rows), base.shape[1]*4+1))
    grouped = defaultdict(list)
    for i, r in enumerate(rows):
        grouped[(r["session_id"], r["recording_id"], r["source"])].append(i)
    for indices in grouped.values():
        history, previous = [], None
        for i in sorted(indices, key=lambda j: rows[j]["end_t"]):
            if not rows[i]["valid"] or previous is None or rows[i]["end_t"]-previous > 2.01:
                history = []
            if rows[i]["valid"]:
                history = (history+[base[i]])[-3:]
            h = np.stack(history) if history else np.zeros((1, base.shape[1]))
            output[i] = np.concatenate((base[i], h.mean(0), h.std(0), h[-1]-h[0], [len(history)]))
            previous = rows[i]["end_t"]
    return output


def cnn_model(channels, classes, seed=SEED):
    import torch
    torch.manual_seed(seed)
    return torch.nn.Sequential(
        torch.nn.Conv1d(channels, 16, 3, padding=1), torch.nn.ReLU(),
        torch.nn.Conv1d(16, 16, 3, padding=1), torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool1d(1), torch.nn.Flatten(), torch.nn.Linear(16, classes))


def fit_model(family, fit, tune, classes, config):
    valid = np.array([r["valid"] for r in fit])
    x = matrix(fit, family)[valid]
    y = np.array([classes.index(r["label"]) for r in fit])[valid]
    if family != "cnn":
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=config["trees"], min_samples_leaf=config["leaf"],
                 max_depth=config.get("depth"), class_weight="balanced", random_state=SEED, n_jobs=1)
        model.fit(x, y)
        return model, {"seed": SEED}
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = cnn_model(x.shape[1], len(classes))
    tx, ty = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)
    vmask = np.array([r["valid"] for r in tune])
    vx = torch.tensor(matrix(tune, family)[vmask])
    vy = torch.tensor([classes.index(r["label"]) for r in tune if r["valid"]])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=.001)
    counts = np.bincount(y, minlength=len(classes))
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(len(y)/(len(classes)*counts), dtype=torch.float32))
    best, state, epoch, bad, history = float("inf"), None, 0, 0, []
    for step in range(config["epochs"]):
        model.train()
        optimizer.zero_grad()
        loss = loss_fn(model(tx), ty)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite CNN training loss")
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            value = float(loss_fn(model(vx), vy))
        if not np.isfinite(value):
            raise ValueError("Nonfinite CNN validation loss")
        history.append(value)
        if value < best-1e-4:
            best, state, epoch, bad = value, copy.deepcopy(model.state_dict()), step+1, 0
        else:
            bad += 1
        if bad >= 5:
            break
    model.load_state_dict(state)
    model.eval()
    return model, dict(seed=SEED, best_epoch=epoch, restored_best=True, tuning_loss=history)


def probabilities(model, family, rows, classes):
    x = matrix(rows, family)
    if family == "cnn":
        import torch
        model.eval()
        with torch.no_grad():
            p = torch.softmax(model(torch.tensor(x)), 1).numpy()
    else:
        if list(model.classes_) != list(range(len(classes))):
            raise ValueError("Checkpoint class ordering mismatch")
        p = model.predict_proba(x)
    if not np.isfinite(p).all() or not np.allclose(p.sum(1), 1):
        raise ValueError("Invalid model probabilities")
    return p


def predictions(p, rows, classes, threshold):
    return [classes[int(v.argmax())] if row["valid"] and threshold is not None and v.max() >= threshold
            else "UNKNOWN" for v, row in zip(p, rows)]


def save_checkpoint(folder, model, family, metadata):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    if family == "cnn":
        import torch
        torch.save(model.state_dict(), folder/"weights.pt")
        filename = "weights.pt"
    else:
        import joblib
        joblib.dump(model, folder/"forest.joblib", compress=3)
        filename = "forest.joblib"
    write_new(folder/"checkpoint.json", dict(metadata, family=family, file=filename,
              sha256=sha(folder/filename), deployable=False, research_only=True))


def load_checkpoint(folder, trusted=False):
    folder = Path(folder)
    meta = json.loads((folder/"checkpoint.json").read_text())
    expected = "weights.pt" if meta["family"] == "cnn" else "forest.joblib"
    if meta["file"] != expected or sha(folder/expected) != meta["sha256"] or meta["deployable"] is not False:
        raise ValueError("Checkpoint integrity/schema mismatch")
    if meta["family"] == "cnn":
        import torch
        model = cnn_model(meta["input_shape"][0], len(meta["classes"]))
        model.load_state_dict(torch.load(folder/expected, map_location="cpu", weights_only=True))
        model.eval()
    else:
        if not trusted:
            raise ValueError("Joblib is executable pickle; explicit trusted=True required")
        import joblib
        model = joblib.load(folder/expected)
    return model, meta


def run(index_path, output, epochs=12, trees=100, families=("rf", "temporal_rf", "cnn")):
    if type(epochs) is not int or not 1 <= epochs <= 1000 or type(trees) is not int or not 1 <= trees <= 2000:
        raise ValueError("Invalid experiment budget")
    if not families or not set(families) <= {"rf", "temporal_rf", "cnn"}:
        raise ValueError("Invalid model families")
    rows, provenance = dataset(index_path)
    classes = sorted({r["label"] for r in rows})
    if len(classes) < 2:
        raise ValueError("Need at least two classes")
    folds = [(grouping, group, parts) for grouping in ("session_id", "room")
             for group, parts in partitions(rows, grouping)]
    if not folds:
        raise ValueError("No valid evaluation folds")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    import sklearn
    environment = dict(python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__)
    if "cnn" in families:
        import torch
        environment["torch"] = torch.__version__
    code = {p.name: sha(p) for p in [Path(__file__), Path(__file__).with_name("phantom_fusion.py"),
                                   Path(__file__).with_name("phantom_recording.py"),
                                   Path(__file__).with_name("csi_evaluation.py")]}
    write_new(output/"protocol.json", dict(provenance=provenance, classes=classes, seed=SEED, code=code,
        environment=environment, frozen_sessions=FROZEN, reserved_calibration=RESERVED_CALIBRATION,
        families=families, epochs=epochs, trees=trees, deployable=False,
        room_evaluation="new room WITH its explicit pre-recorded empty reference; not zero-shot",
        threshold_policy="quality-valid calibration windows only; invalid assessment windows remain UNKNOWN"))
    reports = []
    started = time.perf_counter()
    with (output/"trials.jsonl").open("x") as log:
        for grouping, group, parts in folds:
            for family in families:
                candidates = ([dict(epochs=epochs, lr=lr) for lr in (.001, .003)] if family == "cnn"
                              else [dict(trees=trees, leaf=leaf, depth=None) for leaf in (1, 4)])
                best = None
                for config in candidates:
                    model, diagnostics = fit_model(family, parts["fit"], parts["tune"], classes, config)
                    p = probabilities(model, family, parts["tune"], classes)
                    score = recording_report(parts["tune"], predictions(p, parts["tune"], classes, 0.),
                                             classes, repetitions=0)["recording_metrics"]["macro_f1"]
                    trial = dict(grouping=grouping, held_out=group, family=family, config=config,
                                 tuning_recording_f1=score, diagnostics=diagnostics)
                    log.write(encode(trial)+"\n")
                    log.flush()
                    if best is None or score > best[0]:
                        best = (score, model, config, diagnostics)
                _, model, config, diagnostics = best
                cal = [r for r in parts["calibration"] if r["valid"]]
                cp = probabilities(model, family, parts["calibration"], classes)
                cp = cp[[r["valid"] for r in parts["calibration"]]]
                calibration = TemperatureCalibration().fit(cp, cal, parts["fit"]+parts["tune"], FROZEN)
                cp = calibration.transform(cp)
                policy = select_threshold(cp, cal, classes, fit_rows=parts["fit"]+parts["tune"],
                        calibration_sessions=calibration.sessions, frozen_test_sessions=FROZEN)
                threshold = policy["selected"]["threshold"] if policy["selected"] else None
                held = parts["assessment"]
                raw = probabilities(model, family, held, classes)
                calibrated = calibration.transform(raw)
                predicted = predictions(calibrated, held, classes, threshold)
                valid = np.array([r["valid"] for r in held])
                counts = Counter((r["session_id"], r["recording_id"]) for r in held if r["valid"])
                weights = [1/counts[(r["session_id"], r["recording_id"])] for r in held if r["valid"]]
                checkpoint = output / f"{grouping}-{group}-{family}"
                split = {k: sorted({r["session_id"] for r in v}) for k, v in parts.items()}
                save_checkpoint(checkpoint, model, family, dict(
                    classes=classes, input_shape=list(matrix(parts["fit"], family).shape[1:]),
                    config=config, diagnostics=diagnostics, partition=split, provenance=provenance,
                    temperature=calibration.temperature, threshold=threshold,
                    mode=provenance["mode"], environment=environment, code=code))
                restored, _ = load_checkpoint(checkpoint, trusted=True)
                parity = float(np.max(np.abs(probabilities(restored, family, held, classes)-raw)))
                if parity > 1e-7:
                    raise ValueError("Checkpoint reload prediction mismatch")
                report = dict(grouping=grouping, held_out=group, family=family, config=config,
                    partition=split, temperature=calibration.temperature, threshold=threshold,
                    threshold_selection=policy, checkpoint=str(checkpoint.resolve()),
                    reload_max_abs_difference=parity, valid_windows=int(valid.sum()), windows=len(held),
                    window_metrics=classification_metrics([r["label"] for r in held], predicted, classes),
                    **recording_report(held, predicted, classes, repetitions=0))
                if valid.any():
                    report["probability_metrics_quality_valid"] = probability_metrics(
                        calibrated[valid], [r["label"] for r in held if r["valid"]], classes, weights)
                reports.append(report)
    result = dict(software_fixture_only=provenance["mode"] == "SIMULATION",
                  physical_accuracy_claim=False, deployable=False, rows=len(rows),
                  invalid_windows=sum(not r["valid"] for r in rows), folds=len(folds),
                  elapsed_s=time.perf_counter()-started, reports=reports,
                  uncertainty="No confidence intervals claimed from small fixture folds; windows are dependent.")
    write_new(output/"results.json", result)
    write_new(output/"manifest.json", {str(p.relative_to(output)): sha(p) for p in output.rglob("*") if p.is_file()})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--trees", type=int, default=100)
    args = parser.parse_args()
    result = run(args.index, args.output, args.epochs, args.trees)
    print(encode({k: result[k] for k in ("rows", "folds", "invalid_windows", "elapsed_s", "deployable")}))


if __name__ == "__main__":
    main()
