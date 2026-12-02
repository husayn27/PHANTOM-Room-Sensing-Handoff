"""Simulate a dispatch request after an exit candidate; one JSON log per policy."""
import json
from pathlib import Path

def request_time(seconds, sensors, hold):
    quiet = 0
    for second, row in enumerate(seconds, 1):
        clear = all(row[i] is not None and row[i] < 0.5 for i in sensors)
        quiet = quiet + 1 if clear else 0
        if quiet >= hold:
            return second
    return None

def main():
    trials = json.loads(Path(__file__).with_name("trials.json").read_text())
    for mode, sensors in (("both", [0, 1]), ("radar1", [0]), ("radar2", [1])):
        for hold in (1, 2, 3, 5):
            calls = {t["id"]: request_time(t["seconds"], sensors, hold) for t in trials}
            counts = {}
            for label in ("both_exiting", "one_exits_one_stationary"):
                group = [calls[t["id"]] for t in trials if t["label"] == label]
                counts[label] = [sum(time is not None for time in group), len(group)]
            print(json.dumps(dict(sensors=mode, hold_seconds=hold,
                                  requests_per_scenario=counts, seconds_from_clip_start=calls)))
if __name__ == "__main__":
    main()
