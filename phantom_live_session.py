"""Continuous recording of live Studio decisions with optional operator-marked ground truth.

Every LIVE hardware decision is appended to a JSONL file together with sensor health, expert evidence,
tracker state and spatial estimates. The operator may mark the actual occupancy at any time; decisions
are only scored once their 4 s window lies entirely after the mark (plus 1 s for movement), so the
moment of walking in or out is never counted against the model.
"""
from collections import deque
import json
from pathlib import Path
import threading
import time

SETTLE_NS = 5_000_000_000
SOURCES = ("phase8", "tracker", "cnn", "wifi", "radar", "combined")
TRUTHS = ("OCCUPIED", "VACANT")
ACTIVITIES = ("EMPTY", "STATIONARY", "WALKING")
ACTIVITY_OCCUPANCY = {"EMPTY": "VACANT", "STATIONARY": "OCCUPIED", "WALKING": "OCCUPIED"}


def _json(o):
    return o.item() if hasattr(o, "item") else str(o)


def tracker_occupancy(state):
    return "OCCUPIED" if state in ("ENTERING", "OCCUPIED", "EXITING") else state


class LiveSession:
    def __init__(self, folder, header):
        self.lock = threading.Lock()
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder/f"session-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
        self.file = self.path.open("x", buffering=1)
        self.started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.records = 0
        self.truth = None
        self.marks = 0
        self.error = None
        self.tally = {s: dict(n=0, unknown=0, tp=0, fp=0, tn=0, fn=0) for s in SOURCES}
        self.activity_tally = {s: dict(n=0, correct=0, unknown=0) for s in SOURCES}
        self.mistakes = deque(maxlen=12)
        self._write(dict(kind="header", utc=self.started_utc, settle_s=SETTLE_NS/1e9, **header))

    def _write(self, rec):
        self.file.write(json.dumps(rec, default=_json, separators=(",", ":"))+"\n")

    def mark(self, occupancy, note, now_ns, activity=None):
        if occupancy not in TRUTHS+(None,):
            raise ValueError("Actual occupancy must be OCCUPIED, VACANT or null (stop marking)")
        if activity is not None:
            if activity not in ACTIVITIES:
                raise ValueError("Actual activity must be EMPTY, STATIONARY or WALKING")
            occupancy = ACTIVITY_OCCUPANCY[activity]
        if not isinstance(note, str) or len(note) > 500:
            raise ValueError("Note must be text up to 500 characters")
        with self.lock:
            self.truth = None if occupancy is None else dict(occupancy=occupancy, activity=activity,
                                                             since_ns=now_ns, note=note,
                                                             utc=time.strftime("%H:%M:%S"))
            self.marks += 1
            self._write(dict(kind="truth", t_ns=now_ns, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                             occupancy=occupancy, activity=activity, note=note))

    def log(self, rec, simulated):
        with self.lock:
            truth = self.truth
            scored = (truth is not None and not simulated and rec["t_ns"]-truth["since_ns"] >= SETTLE_NS)
            rec.update(kind="decision", truth=truth and truth["occupancy"],
                       truth_activity=truth and truth.get("activity"), scored=scored)
            if scored:
                preds = dict(phase8=rec["phase8"]["occupancy"],
                             tracker=tracker_occupancy(rec["tracker"]["state"]),
                             cnn=(rec.get("cnn") or {}).get("occupancy"))
                for source in ("wifi", "radar", "combined"):
                    preds[source] = (((rec.get("comparison") or {}).get("predictions") or {}).get(source) or {}).get("occupancy")
                for src, pred in preds.items():
                    c = self.tally[src]
                    c["n"] += 1
                    if pred not in TRUTHS:
                        c["unknown"] += 1
                    elif truth["occupancy"] == "OCCUPIED":
                        c["tp" if pred == "OCCUPIED" else "fn"] += 1
                    else:
                        c["fp" if pred == "OCCUPIED" else "tn"] += 1
                if truth.get("activity"):
                    labels = dict(phase8=rec["phase8"].get("label"),
                                  cnn=(rec.get("cnn") or {}).get("label"))
                    for source in ("wifi", "radar", "combined"):
                        labels[source] = (((rec.get("comparison") or {}).get("predictions") or {}).get(source) or {}).get("label")
                    for src, pred in labels.items():
                        a = self.activity_tally[src]
                        a["n"] += 1
                        if pred in ACTIVITIES:
                            a["correct"] += int(pred == truth["activity"])
                        else:
                            a["unknown"] += 1
                if preds["phase8"] != truth["occupancy"]:
                    p = rec["phase8"]
                    self.mistakes.appendleft(dict(utc=rec["utc"], truth=truth["occupancy"], predicted=p["occupancy"],
                                                  label=p["label"], p_occupied=p["p_occupied"], mode=p["mode"],
                                                  basis=p["basis"], tracker=rec["tracker"]["state"]))
            self._write(rec)
            self.records += 1

    def summary(self, now_ns):
        with self.lock:
            truth = dict(self.truth) if self.truth else None
            if truth:
                truth["settling_s"] = round(max(0, SETTLE_NS-(now_ns-truth["since_ns"]))/1e9, 1)
            scores = {}
            for src, c in self.tally.items():
                decided = c["tp"]+c["fp"]+c["tn"]+c["fn"]
                scores[src] = dict(c, accuracy=None if not decided else (c["tp"]+c["tn"])/decided,
                                   false_vacant_rate=None if not c["tp"]+c["fn"] else c["fn"]/(c["tp"]+c["fn"]),
                                   false_occupied_rate=None if not c["fp"]+c["tn"] else c["fp"]/(c["fp"]+c["tn"]))
            activity_scores = {}
            for src, a in self.activity_tally.items():
                decided = a["correct"]+(a["n"]-a["correct"]-a["unknown"])
                activity_scores[src] = dict(a, accuracy=None if not decided else a["correct"]/decided)
            return dict(path=str(self.path), started_utc=self.started_utc, records=self.records, marks=self.marks,
                        truth=truth, scores=scores, activity_scores=activity_scores,
                        mistakes=list(self.mistakes), error=self.error,
                        settle_s=SETTLE_NS/1e9,
                        basis="Scored only while you mark the actual state, from 5 s after each mark; "
                              "decisions overlap (4 s windows every 0.4 s), so counts overstate independent evidence.")

    def close(self):
        with self.lock:
            if not self.file.closed:
                self.file.close()
