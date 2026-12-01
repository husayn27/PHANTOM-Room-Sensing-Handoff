#!/usr/bin/env python3
"""HDI plan tests."""
from hdi_plan import (DEVICE_IDS, SPLITS, ZONES, assign_partitions,
                      flat_trials, plan)


def test_plan_structure():
    p = plan()
    assert p["schema"] == "phantom-hdi-plan-v1"
    assert set(p["blocks"]) == set("ABCDEFG")
    assert len(p["zones"]) == 5
    assert len(p["participants"]) == 3
    assert len(p["devices"]) == 6


def test_block_b_covers_all_device_zone_combos():
    p = plan()
    b = p["blocks"]["B"]["trials"]
    combos = [t for t in b if t["trial_id"].startswith("B")
              and t["trial_id"] <= "B30"]
    assert len(combos) == 30
    seen = {(t["labels"]["devices"][0]["id"],
             t["labels"]["devices"][0]["zone"]) for t in combos}
    assert seen == {(d, z) for d in DEVICE_IDS for z in ZONES}


def test_block_d_counts_and_annotations():
    p = plan()
    for t in p["blocks"]["D"]["trials"]:
        assert "count_pre" in t["labels"] and "count_post" in t["labels"]
        assert "doorway_enter" in t["annotations_expected"] or \
               "doorway_exit" in t["annotations_expected"]


def test_block_f_waives_health_gate():
    p = plan()
    assert all(t["health_required"] is False
               for t in p["blocks"]["F"]["trials"])
    non_f = [t for bk in "ABCDEG" for t in p["blocks"][bk]["trials"]]
    assert all(t["health_required"] for t in non_f if not t["blind"])


def test_block_g_blind_and_block_e_continuous():
    p = plan()
    assert all(t["blind"] for t in p["blocks"]["G"]["trials"])
    assert p["blocks"]["E"]["continuous"] is True
    assert len(p["blocks"]["E"]["trials"]) == 12
    cfg = p["blocks"]["E"]["group_event_config"]
    assert cfg["threshold_people"] == 2 and cfg["window_s"] == 15


def test_partition_predeclaration_covers_all_splits():
    trials = assign_partitions(flat_trials())
    splits = {t["split"] for t in trials}
    assert splits == set(SPLITS)
    for blk in "ABCDEFG":
        s = {t["split"] for t in trials if t["trial_id"].startswith(blk)}
        assert s == set(SPLITS), blk
    ids = [t["trial_id"] for t in trials]
    assert len(ids) == len(set(ids))  # whole trials, no leakage
