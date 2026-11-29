"""Independent complete software-only exercise, including grouped five-family comparison."""
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from phantom_recording import sha, write_new
from phantom_research import freeze, propose_split, run
from test_phantom_phase5 import research_fixture

phase = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
if len(sys.argv) > 1:
    (phase/"outputs").mkdir(parents=True, exist_ok=False)
fixture = phase/"software-fixture"
fixture.mkdir(exist_ok=False)
index = research_fixture(fixture)
split = phase/"grouped-split.json"
propose_split(index, split)
results = []
for name in ("primary", "reproduced"):
    frozen = phase/f"{name}-freeze.json"
    freeze(index, split, frozen, trees=100, epochs=20)
    results.append(run(index, split, frozen, phase/f"research-{name}", True, trees=100, epochs=20))
a, b = copy.deepcopy(results)
for r in a["reports"]+b["reports"]:
    for key in ("elapsed_s", "latency_median_ms", "latency_p95_ms"):
        r.pop(key)
if a != b:
    raise ValueError("Independent metric reproduction failed")
weights_equal = True
for family in ("rf", "cnn", "csi_rf", "radar_rf", "late_rf"):
    x = json.loads((phase/f"research-primary/{family}/checkpoint.json").read_text())
    y = json.loads((phase/f"research-reproduced/{family}/checkpoint.json").read_text())
    weights_equal &= x["sha256"] == y["sha256"]
write_new(phase/"outputs/reproduction.json", dict(metrics_identical=a == b, weight_hashes_identical=weights_equal,
           software_fixture_only=True, physical_accuracy_claim=False, split_sha256=sha(split)))
print(json.dumps(dict(partitions=results[0]["partitions"], families=len(a["reports"]), metrics_identical=True,
                      weight_hashes_identical=weights_equal)))
