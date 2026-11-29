"""Prospective first-day schedule, not fabricated observations or accuracy targets."""
import random

from phantom_recording import identifier


def first_day(session="D1-S01", room="ROOM01", participants=("P01", "P02"),
              operator="OP01", cohort="fixed-scale-shift0", duration_s=34, prep_s=15):
    for value in [session, room, operator, cohort, *participants]:
        identifier(value)
    if len(participants) < 2 or len(set(participants)) != len(participants):
        raise ValueError("First-day multiple-person trials require two distinct participants")
    rng, trials = random.Random(1729), []
    def add(activity, people, scenario, reference=False, notes=""):
        trials.append(dict(recording=f"R{len(trials)+1:03}", session=session, room=room, operator=operator,
            cohort=cohort, activity=activity, count=len(people), participants=list(people), scenario=scenario,
            duration_s=max(34, duration_s) if reference else duration_s, prep_s=prep_s, guard_s=2.,
            empty_reference=reference, notes=notes))
    for block in range(3):
        add("EMPTY", [], f"REFERENCE_BLOCK{block+1}", True,
            "Restore documented layout if safe, then everyone out. Explicitly approve this reference before trials.")
        activities = ["EMPTY", "STANDING", "WALKING", "TWO_PEOPLE"]
        rng.shuffle(activities)
        for activity in activities:
            people = [] if activity == "EMPTY" else participants[:2] if activity == "TWO_PEOPLE" else participants[:1]
            scenario = {"EMPTY": "EMPTY_CONTROL",
                "STANDING": ["S1_TOWARD_RX", "S1_SIDE_ON", "S2_OFF_LINK"][block],
                "WALKING": ["W1_CROSS_LINK", "W2_ALONG_LINK", "W3_OFF_LINK"][block],
                "TWO_PEOPLE": ["BOTH_STANDING", "ONE_WALKING", "BOTH_WALKING"][block]}[activity]
            add(activity, people, scenario)
        add("MOVING_FURNITURE", participants[:1], ["PUSH_LIGHT_CHAIR", "MOVE_LIGHT_BOX", "REPOSITION_LIGHT_CHAIR"][block],
            notes="Human mover remains count 1. Only safe approved lightweight objects. Profile invalidates after this trial.")
    return dict(schema="phantom-first-day-v1", seed=1729, scope="commissioning/development only",
                trials=trials, physical_accuracy_claim=False)
