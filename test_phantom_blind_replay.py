#!/usr/bin/env python3
"""Ph16 blind replay tests (simulated state dicts only)."""
import json

from phantom_blind_replay import BlindSession, sanitize


def test_sanitize_redacts_truth_recursively():
    state = {
        "trials_by_category": {"WALKING": [{"recording_id": "T001",
                                            "activity": "WALKING",
                                            "kind": "activity",
                                            "notes": "spot A"}]},
        "replay": {"trial": {"activity": "SITTING", "block": 2}},
        "comparison": {"predictions": {"combined": {"pred": "occupied",
                                                    "conf": 0.9}}},
        "selected_decision": {"pred": "occupied"},
        "spatial": {"estimate": {"occ": 1}},  # 'occ' key is truth-ish -> hidden
    }
    s = sanitize(state)
    assert s["trials_by_category"]["WALKING"][0]["activity"] == "[hidden: blind replay]"
    assert s["trials_by_category"]["WALKING"][0]["kind"] == "[hidden: blind replay]"
    assert s["replay"]["trial"]["activity"] == "[hidden: blind replay]"
    # predictions preserved
    assert s["comparison"]["predictions"]["combined"]["pred"] == "occupied"
    assert s["selected_decision"]["pred"] == "occupied"
    # original untouched (deep copy)
    assert state["replay"]["trial"]["activity"] == "SITTING"


def test_blind_session_reveal_logs_and_aggregates(tmp_path):
    log = tmp_path / "reveal.jsonl"
    sess = BlindSession(str(log))
    sess.record("T001", True)
    sess.record("T002", False)
    sess.record("T003", True)
    truth = {"T001": "WALKING", "T002": "EMPTY", "T003": "EMPTY"}
    res = sess.reveal(lambda tid: truth.get(tid))
    assert res["n_scored"] == 3
    assert res["occupancy_agreement"] == round(2 / 3, 4)
    assert len(res["rows"]) == 3
    lines = log.read_text().strip().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["event"] == "blind_reveal"
    assert entry["session_id"] == sess.session_id
    assert sess.revealed


def test_reveal_with_missing_truth_skips(tmp_path):
    log = tmp_path / "r.jsonl"
    sess = BlindSession(str(log))
    sess.record("T001", True)
    sess.record("T999", True)
    res = sess.reveal(lambda tid: "WALKING" if tid == "T001" else None)
    assert res["n_scored"] == 1 and res["occupancy_agreement"] == 1.0
