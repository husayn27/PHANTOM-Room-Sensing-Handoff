"""Tests for the offline AI reliability & uncertainty analysis (phantom_uncertainty)."""
import pytest

import phantom_app as PA
import phantom_uncertainty as U


@pytest.fixture(scope="module")
def app_instance():
    app = PA.create_app()
    yield app
    app.close()


@pytest.fixture(scope="module")
def records(app_instance):
    return U.collect_decision_records(app_instance)


def test_record_collection_ground_truth(records):
    assert len(records) > 150
    static = [r for r in records if r["truth_cls"] is not None]
    assert len(static) > 100  # 9 static trials minus guard zones
    for r in records:
        assert r["label"] in U.CLASSES + ["UNKNOWN"]
        assert r["reliability"] in U.RELIABILITY_ORDER
        assert 0 <= r["n_available"] <= 3
        if r["occupancy"] != "UNKNOWN":
            assert 0.0 <= r["occ_confidence"] <= 1.0


def test_unknown_escalation_is_structural(app_instance):
    res = U.demonstrate_unknown_path(app_instance)
    assert res["unknown_rate"] == 1.0
    assert res["unknown_decisions"] == res["windows"]
    assert "structural" in res["finding"]


def test_calibration_tables(records):
    c3 = U.calibration_table(records, "cls")
    co = U.calibration_table(records, "occ")
    assert c3["n"] > 100 and co["n"] > 150
    for c in (c3, co):
        assert 0.0 <= c["ece"] <= 1.0
        assert 0.0 <= c["accuracy"] <= 1.0
        assert len(c["bins"]) > 0
        for b in c["bins"]:
            assert b["n"] > 0
            assert 0.0 <= b["empirical_accuracy"] <= 1.0


def test_selective_prediction_policies(records):
    rows = U.selective_prediction(records)
    names = [r["policy"] for r in rows]
    assert names[0].startswith("never_abstain")
    base = rows[0]
    assert base["coverage"] == 1.0
    assert base["accepted_occupancy_accuracy"] > 0.9
    for r in rows:
        assert 0.0 <= r["coverage"] <= 1.0
        assert r["n"] <= 179
    # Disagreement veto must strictly reduce coverage and never hurt accepted 3-class accuracy here
    veto = next(r for r in rows if r["policy"].startswith("disagreement_veto"))
    assert veto["coverage"] < 1.0
    assert veto["accepted_macro_accuracy_3cls"] >= base["accepted_macro_accuracy_3cls"]


def test_leakage_safe_threshold_protocol(records):
    res = U.leakage_safe_threshold_eval(records)
    assert len(res["rotations"]) == 3  # one per block
    held = {r["held_out_block"] for r in res["rotations"]}
    assert held == {1, 2, 3}
    for rot in res["rotations"]:
        if rot.get("selected_tau") is not None:
            assert 0.0 < rot["test_coverage"] <= 1.0
            # accepted accuracy must be a valid rate
            assert 0.0 <= rot["test_accepted_occupancy_accuracy"] <= 1.0


def test_reliability_tiers_carry_information(records):
    re = U.reliability_error_analysis(records)
    assert "MEDIUM" in re["by_reliability_tier"] or "HIGH" in re["by_reliability_tier"]
    hi = re["by_reliability_tier"].get("HIGH")
    med = re["by_reliability_tier"].get("MEDIUM")
    if hi and med:
        # The tier signal must rank: HIGH reliability windows are at least as accurate
        assert hi["occupancy_accuracy"] >= med["occupancy_accuracy"]
    assert re["radar_agreement"]["occupancy_accuracy"] >= re["radar_disagreement"]["occupancy_accuracy"]


def test_ood_confidence_probe(app_instance):
    res = U.ood_confidence_check(app_instance)
    assert "recorded" in res and "radar2_blind (OOD)" in res
    ood = res["radar2_blind (OOD)"]
    # Blind injection must increase disagreement detection; confidence on errors stays quantified
    assert ood["disagreement_rate"] > res["recorded"]["disagreement_rate"]
    assert 0.0 <= (ood["mean_occ_confidence_incorrect"] or 0.0) <= 1.0
