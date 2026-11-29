"""Summarize final fixture results and reproducibility; never physical accuracy."""
import argparse
import copy
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from phantom_recording import sha, write_new
from phantom_train import dataset, load_checkpoint, probabilities


def main(output):
    phase = Path(__file__).parent
    a = json.loads((phase/"research-release/results.json").read_text())
    b = json.loads((phase/"research-release-reproduced/results.json").read_text())
    left, right = copy.deepcopy(a["reports"]), copy.deepcopy(b["reports"])
    for report in left+right:
        report.pop("checkpoint")
    if left != right:
        raise ValueError("Independent rerun metrics differ")
    protocol = json.loads((phase/"research-release/protocol.json").read_text())
    if any(sha(ROOT/name) != digest for name, digest in protocol["code"].items()):
        raise ValueError("Research source differs from final source")
    summary = []
    for group in ("session_id", "room"):
        for family in ("rf", "temporal_rf", "cnn"):
            reports = [r for r in a["reports"] if r["grouping"] == group and r["family"] == family]
            summary.append(dict(grouping=group, family=family, folds=len(reports),
                mean_recording_f1=float(np.mean([r["recording_metrics"]["macro_f1"] for r in reports])),
                mean_recording_unknown=float(np.mean([r["recording_metrics"]["unknown_rate"] for r in reports])),
                mean_recording_empty_fpr=float(np.mean([r["recording_metrics"]["empty_false_positive_rate"] for r in reports])),
                mean_standing_recall=float(np.mean([r["recording_metrics"]["per_class"]["STANDING"]["recall"] for r in reports])),
                mean_walking_recall=float(np.mean([r["recording_metrics"]["per_class"]["WALKING"]["recall"] for r in reports])),
                reload_max_abs_difference=max(r["reload_max_abs_difference"] for r in reports)))
    rows, _ = dataset(phase/"software-fixture/index.json")
    latency = []
    import torch
    torch.set_num_threads(1)
    for family in ("rf", "temporal_rf", "cnn"):
        r = next(r for r in a["reports"] if r["family"] == family)
        model, meta = load_checkpoint(r["checkpoint"], trusted=True)
        sample = [next(row for row in rows if row["session_id"] in r["partition"]["assessment"])]
        for _ in range(10):
            probabilities(model, family, sample, meta["classes"])
        times = []
        for _ in range(100):
            start = time.perf_counter()
            probabilities(model, family, sample, meta["classes"])
            times.append((time.perf_counter()-start)*1000)
        latency.append(dict(family=family, median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)),
            checkpoint_weight_bytes=(Path(r["checkpoint"])/meta["file"]).stat().st_size,
            samples=100, warmups=10, scope="precomputed fixture window, tensor/matrix conversion and model only; temporal history reset"))
    checkpoints_identical = []
    for x, y in zip(a["reports"], b["reports"]):
        mx = json.loads((Path(x["checkpoint"])/"checkpoint.json").read_text())
        my = json.loads((Path(y["checkpoint"])/"checkpoint.json").read_text())
        checkpoints_identical.append(mx["sha256"] == my["sha256"])
    result = dict(software_fixture_only=True, physical_accuracy_claim=False, summaries=summary,
        rows=a["rows"], invalid_windows=a["invalid_windows"], folds=a["folds"], models=len(a["reports"]),
        trials=sum(1 for _ in (phase/"research-release/trials.jsonl").open()),
        first_elapsed_s=a["elapsed_s"], repeated_elapsed_s=b["elapsed_s"],
        repeated_metrics_identical=left == right, weight_hashes_identical=all(checkpoints_identical),
        source_hashes_match=True, inference=latency, platform=platform.platform(),
        caveat="Synthetic fixtures and local CPU, not physical accuracy, end-to-end latency, or Raspberry Pi performance.")
    write_new(output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
