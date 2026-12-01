#!/usr/bin/env python3
"""phantom-hardware Ph16: blind replay mode.

Purpose: let an operator (or an evaluation harness) run REPLAY sessions where
ground truth is hidden from every API response, predictions are recorded, and
truth is only revealed by an explicit, logged reveal action that also computes
agreement. Predictions are never ground truth; replay is never physical
validation - this mode exists so that human-in-the-loop checks stay honest.

Design:
- sanitize(state): recursive redaction of a DECLARED set of truth-bearing
  keys, in-place-safe (returns a copy). Unknown future keys that contain
  truth are the caller's risk; the key set is versioned with this file.
- BlindSession: tracks a session id, the trials replayed while blind, and on
  reveal() writes an append-only reveal log (jsonl) and returns aggregate
  agreement (predicted occupied/empty vs truth kind). Aggregates only.
"""
import json
import time
import uuid

SCHEMA = "phantom-blind-replay-v1"

# Declared truth-bearing keys (redacted wherever they appear, recursively).
# Versioned with this schema; extend when new truth fields appear in state().
TRUTH_KEYS = {"activity", "kind", "truth", "label", "labels", "notes",
              "multi_label", "transient", "occ", "n_people", "spot", "zone"}

# Keys whose presence is structural, never redacted even if named above at
# some other depth: predictions and decisions stay visible (they are the
# thing being evaluated, never truth).
PREDICTION_PATH_HINTS = ("pred", "prediction", "decision", "comparison",
                         "selected_decision", "views", "activity_state")


def sanitize(obj):
    """Deep-copy the state with TRUTH_KEYS redacted. Prediction paths are
    preserved: a key under a path containing a PREDICTION_PATH_HINTS segment
    is kept. Lists/dicts are rebuilt; other types passed through."""
    def walk(node, path):
        if isinstance(node, dict):
            out = {}
            hinted = any(h in p for p in path for h in PREDICTION_PATH_HINTS)
            for k, v in node.items():
                if not hinted and k in TRUTH_KEYS:
                    out[k] = "[hidden: blind replay]"
                else:
                    out[k] = walk(v, path + (str(k),))
            return out
        if isinstance(node, list):
            return [walk(v, path) for v in node]
        return node
    return walk(obj, ())


class BlindSession:
    """One blind replay session; reveal() is explicit and logged."""

    def __init__(self, log_path, clock=None):
        self.session_id = uuid.uuid4().hex[:12]
        self.started = time.time()
        self.clock = clock or time.time
        self.log_path = log_path
        self.trials = []       # (trial_id, predicted_occupied: bool|None)
        self.revealed = False

    def record(self, trial_id, predicted_occupied):
        self.trials.append((trial_id, predicted_occupied))

    def reveal(self, truth_lookup):
        """truth_lookup: trial_id -> truth kind ("EMPTY" or "OCCUPIED"-ish).
        Returns aggregate agreement only; logs the reveal event with the
        session id (the log is the audit trail that unblinding happened)."""
        self.revealed = True
        rows, n_ok, n_scored = [], 0, 0
        for tid, pred in self.trials:
            truth = truth_lookup(tid)
            if truth is None or pred is None:
                continue
            truth_occ = str(truth).upper() != "EMPTY"
            n_scored += 1
            ok = bool(pred) == truth_occ
            n_ok += ok
            rows.append({"trial": tid, "predicted_occupied": bool(pred),
                         "truth_occupied": truth_occ, "agree": ok})
        result = {"schema": SCHEMA, "session_id": self.session_id,
                  "revealed_at": self.clock(), "n_trials": len(self.trials),
                  "n_scored": n_scored,
                  "occupancy_agreement": round(n_ok / n_scored, 4)
                  if n_scored else None,
                  "rows": rows}
        with open(self.log_path, "a") as fh:
            fh.write(json.dumps({"event": "blind_reveal",
                                 "session_id": self.session_id,
                                 "ts": result["revealed_at"],
                                 "n_scored": n_scored}) + "\n")
        return result
