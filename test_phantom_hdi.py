#!/usr/bin/env python3
"""HDI conductor tests (no hardware, simulated clock/health/cues)."""
import json
import os

import pytest

from phantom_hdi import ANNOTATION_KINDS, HDIConductor


def _mk(tmp_path, health=True, auto_stop=False, countdown_s=0):
    return HDIConductor(str(tmp_path), health_fn=lambda: (health, {"hz": 20}),
                        cue_fn=lambda n: None, countdown_s=countdown_s,
                        auto_stop=auto_stop)


def _start_recording(c):
    c.select(c.queue[0]["trial_id"])
    c.start()
    c._begin_recording()          # simulate countdown elapse
    return c


def test_queue_partitions_and_block_e_extracted(tmp_path):
    c = _mk(tmp_path)
    assert c.e_phases and len(c.e_phases) == 12
    assert all(not t["trial_id"].startswith("E") for t in c.queue)
    assert {t["split"] for t in c.queue} == {"train", "dev", "test"}
    assert c.state()["e_phases_pending"] == 12


def test_health_gate_blocks_unhealthy_required_trial(tmp_path):
    c = _mk(tmp_path, health=False)
    c.select("A01")
    with pytest.raises(ValueError):
        c.start()
    st = c.start(override_health=True)      # operator override allowed
    assert st["status"] == "countdown"


def test_health_gate_waived_for_block_f(tmp_path):
    c = _mk(tmp_path, health=False)
    c.select("F01")
    st = c.start()
    assert st["status"] == "countdown"
    assert c.health_report["gate_waived"] is True


def test_recording_annotations_and_truth(tmp_path):
    c = _mk(tmp_path)
    _start_recording(c)
    out = c.annotate("doorway_enter", "P1 enters")
    assert out["annotation"]["kind"] == "doorway_enter"
    with pytest.raises(ValueError):
        c.annotate("bogus_kind")
    c.confirm_truth(count_pre=0, count_post=1)
    c.stop(notes="clean run")
    rec = c.done[-1]
    assert rec["status"] == "done"
    assert rec["annotations"][0]["detail"] == "P1 enters"
    assert rec["truth"]["count_post"] == 1
    assert rec["planned"]            # planned kept separate from truth
    assert "predictions" not in rec  # predictions never in the journal


def test_pause_resume_preserves_elapsed(tmp_path):
    c = _mk(tmp_path)
    _start_recording(c)
    c.pause()
    assert c.state()["status"] == "paused"
    c.resume()
    assert c.state()["status"] == "recording"
    c.stop()
    assert c.done[-1]["paused_intervals"]  # pause interval journaled


def test_abort_keeps_record_and_repeat_chains_split(tmp_path):
    c = _mk(tmp_path)
    _start_recording(c)
    c.abort(reason="participant left")
    rec = c.done[-1]
    assert rec["status"] == "aborted" and rec["abort_reason"] == "participant left"
    assert "end_ns" in rec          # raw segment still identifiable
    c.repeat()
    assert c.current["repeat_of"] == rec["trial_id"]
    assert c.current["split"] == rec["split"]


def test_block_e_continuous_session(tmp_path):
    c = _mk(tmp_path)
    c.select("E-SESSION")
    assert c.current["continuous"] is True
    assert c.current["duration_s"] == sum(p["duration_s"] for p in c.e_phases)
    c.start()
    c._begin_recording()
    c.annotate("phase_mark", "E01->E02")
    c.stop()
    assert c.e_phases == []
    rec = c.done[-1]
    assert rec["planned"]["phases"][0]["phase"] == "E01"
    with pytest.raises(ValueError):
        c.select("E-SESSION")       # single session only
    with pytest.raises(ValueError):
        c.repeat()


def test_skip_journals_and_repeat_resurrects(tmp_path):
    c = _mk(tmp_path)
    c.select("A02")
    c.skip(reason="participant not ready")
    rec = c.done[-1]
    assert rec["status"] == "skipped" and "start_ns" not in rec
    assert c.state()["status"] == "idle"
    c.repeat()
    assert c.current["trial_id"].startswith("A02r")


def test_blind_trial_sealed_and_reveal(tmp_path):
    c = _mk(tmp_path)
    c.select("G01")
    c.start()
    c._begin_recording()
    c.confirm_truth(occupants=2)
    st = c.state()
    assert st["current"]["truth"] == "<sealed>"
    c.stop()
    rec = c.done[-1]
    assert rec["blind"] is True
    revealed = c.reveal("G01")
    assert revealed["sealed"] is False and "revealed_utc" in revealed
    with pytest.raises(ValueError):
        c.reveal("A01")


def test_resume_from_journal(tmp_path):
    c = _mk(tmp_path)
    _start_recording(c)
    c.stop()
    c2 = _mk(tmp_path)              # new process on same folder
    assert len(c2.done) == 1
    # select() already popped the trial from c.queue; the reloaded conductor
    # starts from the full queue and drops exactly the finished one.
    assert len(c2.queue) == len(c.queue)
    assert all(t["trial_id"] != c.done[-1]["trial_id"] for t in c2.queue)
    manifest = json.load(open(c2.manifest_path))
    assert manifest["schema"] == "phantom-hdi-trials-v1"
    assert manifest["trial_count"] == 1


def test_readiness_checklist_and_disk(tmp_path):
    c = _mk(tmp_path)
    out = c.readiness(disk_min_gb=0.001)
    ids = {ch["id"] for ch in out["checks"]}
    assert {"sensors", "room_config", "participants", "disk"} <= ids
    assert out["ready"] is False    # room/participants not configured
    c.setup(room={"w": 6, "l": 8}, participants={"P1": "a"},
            acquisition_dir="recordings/hdi")
    out = c.readiness(disk_min_gb=0.001)
    room = next(ch for ch in out["checks"] if ch["id"] == "room_config")
    assert room["ok"] is True
    assert c.disk()["free_gb"] > 0


def test_annotation_kinds_cover_mission_events():
    for k in ("doorway_enter", "device_placed", "failure_onset",
              "failure_detected", "failure_recovered", "unexpected_action",
              "phase_mark"):
        assert k in ANNOTATION_KINDS
