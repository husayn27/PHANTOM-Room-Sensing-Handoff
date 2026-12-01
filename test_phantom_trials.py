"""Trial conductor (phantom_trials) workflow tests."""
import json
import time

import pytest

from phantom_trials import (ACTIVITIES_INDIVIDUAL, ACTIVITIES_TWO_PERSON,
                            SPATIAL_TAGS, TrialConductor, default_sequence,
                            make_trial, validate_trial)


class Cues:
    def __init__(self):
        self.calls = []

    def __call__(self, name):
        self.calls.append(name)


def healthy():
    return True, {"csi_status": "AVAILABLE", "csi_hz": 20.0,
                  "radar1": "AVAILABLE", "radar2": "AVAILABLE"}


def unhealthy():
    return False, {"csi_status": "STALE", "csi_hz": 0.0}


def conductor(tmp_path, sequence=None, health=healthy, countdown_s=0.05):
    cues = Cues()
    c = TrialConductor(str(tmp_path / "session"), sequence=sequence,
                       health_fn=health, cue_fn=cues, countdown_s=countdown_s)
    return c, cues


def one_trial(tid="T001", **kw):
    base = dict(occupant_count=1, participants={"P1": "walking"},
                spatial_tag="between_nodes")
    base.update(kw)
    return make_trial(trial_id=tid, **base)


# ---------------------------------------------------------------- schema
def test_schema_accepts_full_label_space():
    for act in ACTIVITIES_INDIVIDUAL:
        validate_trial(make_trial(trial_id="X", occupant_count=1,
                                  participants={"P1": act},
                                  spatial_tag="between_nodes"))
    for tp in ACTIVITIES_TWO_PERSON:
        validate_trial(make_trial(trial_id="X", occupant_count=2,
                                  participants={}, two_person_activity=tp,
                                  spatial_tag="between_nodes"))
    for tag in SPATIAL_TAGS:
        validate_trial(make_trial(trial_id="X", occupant_count=1,
                                  participants={"P2": "sitting"}, spatial_tag=tag))


def test_schema_rejects_bad_labels():
    with pytest.raises(ValueError):
        make_trial(trial_id="X", occupant_count=3, participants={},
                   spatial_tag="between_nodes")
    with pytest.raises(ValueError):
        make_trial(trial_id="X", occupant_count=1,
                   participants={"P1": "flying"}, spatial_tag="between_nodes")
    with pytest.raises(ValueError):
        make_trial(trial_id="X", occupant_count=1,
                   participants={"P1": "walking"}, spatial_tag="underwater")
    with pytest.raises(ValueError):
        make_trial(trial_id="X", occupant_count=0, participants={},
                   activity="walking", spatial_tag="between_nodes")
    with pytest.raises(ValueError):
        make_trial(trial_id="X", occupant_count=2, participants={},
                   two_person_activity="brawling", spatial_tag="between_nodes")
    with pytest.raises(ValueError):
        make_trial(trial_id="X", occupant_count=2,
                   participants={"P1": "walking"}, spatial_tag="between_nodes")


def test_two_person_independent_activities_allowed():
    t = make_trial(trial_id="X", occupant_count=2,
                   participants={"P1": "sitting", "P2": "walking"},
                   spatial_tag="off_path")
    assert t["two_person_activity"] is None


# --------------------------------------------------------------- sequence
def test_default_sequence_valid_and_split_pattern():
    seq = default_sequence()
    assert len(seq) >= 40
    assert [t["trial_id"] for t in seq] == [f"T{i+1:03d}" for i in range(len(seq))]
    assert seq[0]["occupant_count"] == 0  # empty reference first
    groups = {}
    for t in seq:
        key = (t["occupant_count"], t.get("two_person_activity"),
               tuple(sorted(a for a in t["participants"].values() if a)),
               t["spatial_tag"], t.get("distance_m"))
        groups.setdefault(key, []).append(t)
    for key, trials in groups.items():
        for i, t in enumerate(trials):
            expected = "test" if (i + 1) % 3 == 0 else "train"
            assert t["split"] == expected, (key, i, t["split"])
            assert t["repetition"] == i + 1


# ------------------------------------------------------------ state machine
def wait_for(cond, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_start_record_stop_writes_trial(tmp_path):
    c, cues = conductor(tmp_path, sequence=[one_trial()], countdown_s=1.5)
    c.setup(room="classroom-101", participants={"P1": "shivam", "P2": "guest"},
            sensor_positions="TX window 2.1 m, RX door 3.4 m apart",
            acquisition_dir="recordings/classroom/acq-x")
    state = c.start()
    assert state["status"] == "countdown"
    assert wait_for(lambda: c.state()["status"] == "recording")
    time.sleep(0.05)
    c.stop(notes="clean take")
    lines = (tmp_path / "session" / "trials.jsonl").read_text().strip().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["status"] == "done" and rec["trial_id"] == "T001"
    assert rec["room"] == "classroom-101"
    assert rec["sensor_positions"].startswith("TX window")
    assert rec["acquisition_dir"] == "recordings/classroom/acq-x"
    assert rec["health"]["ok"] is True
    assert rec["duration_s"] > 0 and rec["end_ns"] > rec["start_ns"]
    assert rec["split"] == "train"
    assert "countdown" in cues.calls and cues.calls[0] != "error"
    assert cues.calls[-2:] == ["start", "stop"]


def test_health_gate_blocks_start(tmp_path):
    c, cues = conductor(tmp_path, sequence=[one_trial()], health=unhealthy)
    with pytest.raises(ValueError, match="health gate"):
        c.start()
    assert c.state()["status"] == "idle"
    assert "error" in cues.calls
    assert not (tmp_path / "session" / "trials.jsonl").exists()
    # Recovery: healthy again -> trial starts.
    c.health_fn = healthy
    c.start()
    assert wait_for(lambda: c.state()["status"] == "recording")
    c.stop()


def test_skip_during_countdown_and_recording(tmp_path):
    c, cues = conductor(tmp_path, sequence=[one_trial("T001"), one_trial("T002")])
    c.start()
    c.skip(reason="participant not ready")
    assert c.state()["status"] == "idle"
    c.start()
    assert wait_for(lambda: c.state()["status"] == "recording")
    c.skip(reason="bad take")
    lines = (tmp_path / "session" / "trials.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2
    first, second = (json.loads(l) for l in lines)
    assert first["trial_id"] == "T001" and first["status"] == "skipped"
    assert second["trial_id"] == "T002" and second["status"] == "skipped"
    assert first["skip_reason"] == "participant not ready"
    assert second["skip_reason"] == "bad take"


def test_repeat_inherits_split(tmp_path):
    t = one_trial("T001")
    t["split"] = "test"
    c, _ = conductor(tmp_path, sequence=[t])
    c.start()
    assert wait_for(lambda: c.state()["status"] == "recording")
    c.stop()
    c.repeat()
    assert c.current["split"] == "test"
    assert c.current["trial_id"] == "T001r1"
    assert c.current["repeat_of"] == "T001"
    c.start()
    assert wait_for(lambda: c.state()["status"] == "recording")
    c.stop()
    c.repeat()
    assert c.current["trial_id"] == "T001r2"
    assert c.current["split"] == "test"


def test_select_requeues_displaced_current(tmp_path):
    seq = [one_trial("T001"), one_trial("T002")]
    c, _ = conductor(tmp_path, sequence=seq)
    c.select("T002")
    assert c.current["trial_id"] == "T002"
    c.select("T001")
    assert c.current["trial_id"] == "T001"
    assert any(t["trial_id"] == "T002" for t in c.queue)
    with pytest.raises(ValueError):
        c.select("T999")


def test_resume_after_restart(tmp_path):
    seq = [one_trial("T001"), one_trial("T002"), one_trial("T003")]
    folder = tmp_path / "session"
    c, _ = conductor(folder, sequence=seq)
    c.start()
    assert wait_for(lambda: c.state()["status"] == "recording")
    c.stop()
    c.start()
    assert wait_for(lambda: c.state()["status"] == "recording")
    c.skip(reason="bad take")
    # Simulate a studio restart: new conductor, same folder + sequence.
    c2, _ = conductor(folder, sequence=[one_trial("T001"), one_trial("T002"),
                                        one_trial("T003")])
    st = c2.state()
    assert st["completed"] == 2            # journal fully restored
    assert st["remaining"] == 1            # T003 is all that is left
    assert st["next_up"][0]["trial_id"] == "T003"
    c2.repeat()                            # resurrects the skipped T002
    assert c2.current["trial_id"] == "T002r1"
    assert c2.current["split"] == c2.done[-1]["split"]


def test_manifest_integrity(tmp_path):
    c, _ = conductor(tmp_path, sequence=[one_trial("T001"), one_trial("T002")])
    c.setup(room="classroom-101", acquisition_dir="recordings/classroom/acq-x")
    c.start()
    assert wait_for(lambda: c.state()["status"] == "recording")
    c.stop()
    c.start()
    assert wait_for(lambda: c.state()["status"] == "recording")
    c.skip(reason="noise")
    manifest = json.loads((tmp_path / "session" / "manifest.json").read_text())
    assert manifest["schema"] == "phantom-trials-v1"
    assert manifest["room"] == "classroom-101"
    assert manifest["trial_count"] == 2
    assert manifest["trials"][0]["trial_id"] == "T001"
    assert manifest["trials"][1]["status"] == "skipped"
    assert manifest["splits"] == {"train": 2, "test": 0}
    assert manifest["acquisition_dir"] == "recordings/classroom/acq-x"
    assert "csi_b64_20hz" in manifest["streams"]
    assert len(manifest["label_schema"]["activities_individual"]) == 13
    assert len(manifest["label_schema"]["activities_two_person"]) == 12
    jsonl_count = len((tmp_path / "session" / "trials.jsonl").read_text().strip().splitlines())
    assert manifest["trial_count"] == jsonl_count
