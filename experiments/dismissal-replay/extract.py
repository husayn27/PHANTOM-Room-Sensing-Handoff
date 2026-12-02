"""Extract one-second radar summaries from the team's labeled exit scenarios."""
import json
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
dataset = here.parent / "overnight-20261201/dataset"
meta = json.loads((dataset / "dataset-meta.json").read_text())
presence = meta["radar_dims"].index("reported_presence")
trials = []
with np.load(dataset / "dataset.npz", allow_pickle=False) as data:
    for trial in meta["trials"]:
        label = trial["two_person_activity"]
        if label not in {"both_exiting", "one_exits_one_stationary"}:
            continue
        if trial["status"] != "done" or trial["verdict"] != "valid":
            continue
        tid = trial["trial_id"]
        start = trial["start_mono_ns"]
        duration = (trial["end_mono_ns"] - start) // 10**9
        seconds = []
        for s in range(duration):
            row = []
            for radar in ("radar1", "radar2"):
                key = f"{tid}__{radar}"
                t = (data[key + "_t"] - start) / 1e9
                flags = data[key + "_x"][(t >= s) & (t < s+1), presence]
                row.append(round(float(flags.mean()), 3) if len(flags) >= 5 else None)
            seconds.append(row)
        trials.append(dict(id=tid, label=label, split=trial["split"], seconds=seconds))
(here / "trials.json").write_text(json.dumps(trials, indent=2))
