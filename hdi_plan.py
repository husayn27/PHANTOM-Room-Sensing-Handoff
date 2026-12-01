#!/usr/bin/env python3
"""phantom-hardware HDI: declarative guided experiment plan (Blocks A-G).

Single source of truth for the acquisition workspace: every trial, its
duration, operator instructions, expected annotations, whether sensor health
is required (Block F waives it by design), and the split partition declared
at acquisition time (Block G: the previous frozen test partition is SPENT -
these are NEW partitions, blind until reveal).

Schema: phantom-hdi-plan-v1. The workspace renders instructions from this
data; the conductor journals planned vs confirmed truth separately (Phase
13: planned instructions never become inference features).
"""

SCHEMA = "phantom-hdi-plan-v1"

ZONES = ("desk_1", "desk_2", "desk_3", "walking_aisle", "entrance_exit")
ZONE_LABELS = {
    "desk_1": "Desk 1", "desk_2": "Desk 2", "desk_3": "Desk 3",
    "walking_aisle": "Walking aisle", "entrance_exit": "Entrance / exit"}

PARTICIPANT_IDS = ("P1", "P2", "P3")          # pseudonymous, never names
DEVICE_IDS = ("PHONE-01", "PHONE-02", "PHONE-03",
              "LAPTOP-01", "LAPTOP-02", "LAPTOP-03")

SPLITS = ("train", "dev", "test")             # Block G predeclared partitions

_ANNOT = {
    "doorway": ("doorway_enter", "doorway_exit", "count_mark"),
    "device_place": ("device_placed", "device_picked_up", "device_stopped_tx"),
    "failure": ("failure_onset", "failure_detected", "failure_recovered"),
    "phase": ("phase_mark",),
    "correction": ("unexpected_action",),
}


def _t(tid, duration_s, instruction, labels, annotations=(), setup="",
       health_required=True, blind=False):
    return {"trial_id": tid, "duration_s": duration_s,
            "instruction": instruction, "setup": setup,
            "labels": labels, "annotations_expected": list(annotations),
            "health_required": health_required, "blind": blind}


def block_a():
    """Human-only sensing; enrolled devices OUTSIDE the monitored room."""
    setup = "All enrolled devices outside the room. Doors closed."
    T = [_t("A01", 60, "Empty room. Everyone leaves; wait quietly.",
            {"occupants": 0, "seated": 0, "standing": 0, "moving": 0,
             "activity": "empty_room"}, setup=setup)]
    combos = [("A02", 1, "sitting"), ("A03", 1, "standing"),
              ("A04", 1, "walking"), ("A05", 2, "sitting"),
              ("A06", 2, "standing"), ("A07", 2, "walking"),
              ("A08", 3, "sitting"), ("A09", 3, "standing"),
              ("A10", 3, "walking")]
    for tid, n, act in combos:
        T.append(_t(tid, 30,
                    f"{n} participant(s) {act.replace('_', ' ')}. "
                    "Rotate participants and seating positions across repetitions.",
                    {"occupants": n,
                     "seated": n if act == "sitting" else 0,
                     "standing": n if act == "standing" else 0,
                     "moving": n if act == "walking" else 0,
                     "activity": act}, setup=setup))
    T.append(_t("A11", 30, "Two sitting, one walking the aisle.",
                {"occupants": 3, "seated": 2, "standing": 0, "moving": 1,
                 "activity": "mixed"}, setup=setup))
    T.append(_t("A12", 30, "One sitting, two walking the aisle.",
                {"occupants": 3, "seated": 1, "standing": 0, "moving": 2,
                 "activity": "mixed"}, setup=setup))
    T.append(_t("A13", 45, "One person: walk, then sit (transition on cue).",
                {"occupants": 1, "activity": "walk_then_sit",
                 "transitions": ["walking->sitting"]},
                annotations=_ANNOT["phase"], setup=setup))
    T.append(_t("A14", 45, "One person: sit, then stand, then walk (two cues).",
                {"occupants": 1, "activity": "sit_stand_walk",
                 "transitions": ["sitting->standing", "standing->walking"]},
                annotations=_ANNOT["phase"], setup=setup))
    return {"block": "A", "title": "Human-only sensing", "setup": setup,
            "trials": T}


def block_b():
    """Device localization: 30 device-zone combos + multi-device trials."""
    T = []
    setup = ("Placement operator positions the device, confirms with the "
             "PLACED button, then leaves the room before recording starts.")
    i = 0
    for dev in DEVICE_IDS:
        for zone in ZONES:
            i += 1
            T.append(_t(f"B{i:02d}", 30,
                        f"Place {dev} in {ZONE_LABELS[zone]}. Operator leaves. "
                        "Randomize orientation across repetitions.",
                        {"occupants": 0, "devices": [
                            {"id": dev, "zone": zone, "motion": "stationary"}]},
                        annotations=_ANNOT["device_place"], setup=setup))
    extra = [
        ("B31", "All three PHONES on desks, no occupants.",
         [{"id": d, "zone": None, "motion": "stationary"}
          for d in DEVICE_IDS if d.startswith("PHONE")]),
        ("B32", "All three LAPTOPS on desks, no occupants.",
         [{"id": d, "zone": None, "motion": "stationary"}
          for d in DEVICE_IDS if d.startswith("LAPTOP")]),
        ("B33", "ALL SIX devices placed, no occupants.",
         [{"id": d, "zone": None, "motion": "stationary"} for d in DEVICE_IDS]),
        ("B34", "ALL SIX devices in ALTERNATIVE positions, no occupants.",
         [{"id": d, "zone": None, "motion": "stationary"} for d in DEVICE_IDS]),
        ("B35", "A registered device STOPS transmitting mid-trial "
                "(mark the stop time).", []),
    ]
    for tid, instr, devs in extra:
        T.append(_t(tid, 60, instr,
                    {"occupants": 0, "devices": devs},
                    annotations=_ANNOT["device_place"] + ("device_stopped_tx",),
                    setup=setup))
    T.append(_t("B36", 45,
                "Body obstruction variant: one person stands between the "
                "observers and a placed phone (multipath investigation).",
                {"occupants": 1, "devices": [
                    {"id": "PHONE-01", "zone": "desk_1", "motion": "stationary"}]},
                annotations=_ANNOT["device_place"], setup=setup))
    return {"block": "B", "title": "Device localization", "setup": setup,
            "note": ("Distinguish in-room presence from wireless detectability "
                     "outside the room: if the host laptop is enrolled, it "
                     "stays at the host desk and is not a movable device."),
            "trials": T}


def block_c():
    combos = [
        ("C01", "One person walks the aisle; ALL devices stationary.", 1, []),
        ("C02", "One person walks carrying their phone.", 1, ["PHONE-01"]),
        ("C03", "One person walks carrying their laptop.", 1, ["LAPTOP-01"]),
        ("C04", "One person walks carrying BOTH phone and laptop.", 1,
         ["PHONE-01", "LAPTOP-01"]),
        ("C05", "Seated person slides a phone across the desk.", 1, ["PHONE-01"]),
        ("C06", "Seated person repositions a laptop on the desk.", 1,
         ["LAPTOP-01"]),
        ("C07", "Two people walk; devices remain stationary.", 2, []),
        ("C08", "Two people walk carrying phones.", 2, ["PHONE-01", "PHONE-02"]),
        ("C09", "Three people walk carrying three phones.", 3,
         ["PHONE-01", "PHONE-02", "PHONE-03"]),
        ("C10", "Three people walk carrying ALL SIX devices.", 3,
         list(DEVICE_IDS)),
        ("C11", "Person puts the phone down mid-trial and keeps walking "
                "(mark the put-down).", 1, ["PHONE-01"]),
        ("C12", "Person picks a laptop up and changes zone "
                "(mark pick-up and zone change).", 1, ["LAPTOP-01"]),
        ("C13", "Two people exchange devices mid-trial (mark the exchange).",
         2, ["PHONE-01", "PHONE-02"]),
        ("C14", "One person moves while two remain seated.", 3, []),
    ]
    T = []
    for tid, instr, n, devs in combos:
        T.append(_t(tid, 45, instr,
                    {"occupants": n,
                     "devices": [{"id": d, "zone": None,
                                  "motion": "carried"} for d in devs],
                     "record": "human and device movement independently"},
                    annotations=_ANNOT["device_place"] + _ANNOT["correction"]))
    return {"block": "C", "title": "Human and device movement", "trials": T}


def block_d():
    """Entry/exit events: doorway timestamps + pre/post counts required."""
    combos = [
        ("D01", "One person enters an empty room.", "enter", 0, 1),
        ("D02", "A second person enters (one present).", "enter", 1, 2),
        ("D03", "A third person enters (two present).", "enter", 2, 3),
        ("D04", "One person leaves WITHOUT devices.", "exit", 3, 2),
        ("D05", "That person returns.", "enter", 2, 3),
        ("D06", "One person leaves WITH their phone.", "exit", 3, 2),
        ("D07", "That person returns WITH their phone.", "enter", 2, 3),
        ("D08", "Two people leave together.", "exit", 3, 1),
        ("D09", "Two people return together.", "enter", 1, 3),
        ("D10", "All three leave, devices left behind.", "exit", 3, 0),
        ("D11", "All three return.", "enter", 0, 3),
        ("D12", "All three leave WITH all six devices.", "exit", 3, 0),
    ]
    T = []
    for tid, instr, kind, pre, post in combos:
        T.append(_t(tid, 45, instr +
                    " Mark the doorway crossing with the DOORWAY button at the "
                    "moment of crossing; confirm pre/post counts.",
                    {"event": kind, "count_pre": pre, "count_post": post},
                    annotations=_ANNOT["doorway"] + _ANNOT["correction"]))
    return {"block": "D", "title": "Entry and exit",
            "note": ("Operator can log unexpected actions with the CORRECTION "
                     "button; corrections become confirmed-truth annotations."),
            "trials": T}


def block_e():
    """Continuous classroom lifecycle: one recording, 12 phase marks."""
    phases = [
        ("E01", "Empty classroom.", 45),
        ("E02", "P1 enters carrying phone + laptop.", 45),
        ("E03", "P2 and P3 enter with their devices.", 45),
        ("E04", "Everyone sits and works on laptops.", 60),
        ("E05", "One participant walks; devices stay on desks.", 45),
        ("E06", "Participants exchange phones.", 45),
        ("E07", "Everyone stands and gathers belongings.", 30),
        ("E08", "Two participants leave carrying devices.", 45),
        ("E09", "Remaining participant stays seated.", 45),
        ("E10", "Remaining participant leaves a laptop behind and exits.", 45),
        ("E11", "That participant returns to retrieve the laptop.", 45),
        ("E12", "Participant leaves with the laptop.", 30),
    ]
    trials = []
    for pid, instr, dur in phases:
        trials.append(_t(pid, dur, instr,
                         {"phase": pid, "continuous_recording": True},
                         annotations=_ANNOT["phase"] + _ANNOT["doorway"]
                         + _ANNOT["device_place"] + _ANNOT["correction"]))
    return {"block": "E", "title": "Classroom lifecycle simulation",
            "continuous": True,
            "group_event_config": {"threshold_people": 2, "window_s": 15,
                                   "evidence": ("occupant-count trend",
                                                "doorway movement",
                                                "temporal persistence"),
                                   "device_evidence": "supplementary only"},
            "trials": trials}


def block_f():
    """Failure and security exercises; health gate WAIVED by design."""
    combos = [
        ("F01", "Disconnect ONE ESP32 receiver mid-trial.", "esp32_disconnect"),
        ("F02", "Stop the transmitter (TX failure).", "tx_failure"),
        ("F03", "Disconnect one radar sensor.", "radar_disconnect"),
        ("F04", "Reconnect the disconnected sensor (recovery).", "reconnect"),
        ("F05", "Induce packet loss / sync degradation "
                "(move a node near interference).", "packet_loss"),
        ("F06", "Furniture rearrangement between trials.", "furniture"),
        ("F07", "Reposition one ESP32 by ~30 cm.", "esp32_reposition"),
        ("F08", "Unknown human movement (jumping jacks, lying down - "
                "anything untrained).", "unknown_movement"),
        ("F09", "A registered device sleeps / stops transmitting.",
         "device_sleep"),
        ("F10", "Everyone stands WITHOUT departing (false-departure probe).",
         "stand_no_depart"),
        ("F11", "Registered asset relocation (move a laptop to another desk).",
         "asset_relocated"),
        ("F12", "Registered asset removal (laptop leaves the room).",
         "asset_removed"),
        ("F13", "Movement OUTSIDE the room without entry (hallway walk).",
         "outside_no_entry"),
    ]
    T = []
    for tid, instr, kind in combos:
        T.append(_t(tid, 45, instr +
                    " Mark failure ONSET when you cause it; detection and "
                    "recovery are marked from the diagnostics panel.",
                    {"failure_kind": kind},
                    annotations=_ANNOT["failure"] + _ANNOT["correction"],
                    health_required=False))
    return {"block": "F", "title": "Security and robustness",
            "note": ("Physical failures are recorded here; software-injected "
                     "failures during replay use the Studio simulation "
                     "controls and are labeled SIMULATED, never physical."),
            "trials": T}


def block_g(n_trials=12):
    """Blind validation: randomized scenarios, truth sealed until reveal."""
    scenarios = [
        "Random: 0-3 occupants, any mix of sitting/standing/walking.",
        "Random: device(s) in random zone(s), occupants optional.",
        "Random: entry/exit event with devices.",
        "Random: mixed human activity + device movement.",
    ]
    T = []
    for i in range(n_trials):
        T.append(_t(f"G{i + 1:02d}", 45, scenarios[i % len(scenarios)],
                    {"randomized": True},
                    annotations=_ANNOT["doorway"] + _ANNOT["device_place"],
                    health_required=False, blind=True))
    return {"block": "G", "title": "Blind validation",
            "note": ("Scenario, counts and labels stay HIDDEN from inference "
                     "until the delayed reveal. The previous frozen test "
                     "partition is SPENT and never reused. Splits "
                     "(train/dev/test) are predeclared at acquisition; whole "
                     "trials stay together (no window-level leakage). "
                     "Target >=5 trials per class; deficits are reported, "
                     "not padded."),
            "trials": T}


def plan():
    blocks = [block_a(), block_b(), block_c(), block_d(), block_e(),
              block_f(), block_g()]
    out = {"schema": SCHEMA, "zones": list(ZONES), "zone_labels": ZONE_LABELS,
           "participants": list(PARTICIPANT_IDS), "devices": list(DEVICE_IDS),
           "splits": list(SPLITS), "blocks": {}}
    for b in blocks:
        out["blocks"][b["block"]] = b
    return out


def flat_trials(plan_doc=None):
    p = plan_doc or plan()
    seq = []
    for bk in ("A", "B", "C", "D", "E", "F", "G"):
        seq.extend(p["blocks"][bk]["trials"])
    return seq


def assign_partitions(trials, every=3):
    """Block G split predeclaration: train,train,dev,train,train,test cycling
    per block so every block contributes to all three partitions. Trials
    never share windows across partitions (whole-trial assignment)."""
    cyc = ("train", "train", "dev", "train", "train", "test")
    counters = {}
    for t in trials:
        blk = t["trial_id"][0]
        i = counters.get(blk, 0)
        t["split"] = cyc[i % len(cyc)]
        counters[blk] = i + 1
    return trials
