"""Phase 9 supervisory agent: deterministic rules that monitor, diagnose, explain and choose fallbacks.

It reads the phase 8 decision, the tracker, anomalies and calibration state. Its only automatic action is
removing Wi-Fi CSI from the activity vote while CSI is severely shifted and a radar is available; radar
occupancy is unaffected by that, because CSI only votes on occupancy when no radar is available. Every
other output is advice. It is a rule engine, not a learned model, and it has not been validated.
"""
SEVERITY = ("info", "warning", "critical")
LEVELS = ("NONE", "LOW", "MEDIUM", "HIGH")
NAMES = dict(radar1="radar 1", radar2="radar 2", csi1="Wi-Fi CSI", accelerometer1="accelerometer", light1="light sensor")


def down(level, steps=1):
    return LEVELS[max(1 if level != "NONE" else 0, LEVELS.index(level)-steps)]


class Supervisor:
    def __init__(self, auto_fallback=True):
        self.auto_fallback = auto_fallback
        self.reset()

    def reset(self):
        self.excluded, self.actions = {}, []

    def mask(self):
        return set(self.excluded)

    def assess(self, t, decision, track, anomalies, calibration, mode):
        active = {a["code"]: a for a in (anomalies or {}).get("active", [])}
        codes = set(active)
        fresh_radar = bool(decision) and any(r in decision.get("available", []) for r in ("radar1", "radar2"))
        actions = []
        shift = active.get("CSI_SHIFT")
        # Hysteresis: exclude on a critical shift, restore only once the shift clears entirely. A real link shift sat
        # near the 10 dB line in the acquisition history and toggled the exclusion 8 times in 10 minutes without this.
        want = bool(self.auto_fallback and shift and fresh_radar and
                    (shift["severity"] == "critical" or "csi1" in self.excluded))
        if want and "csi1" not in self.excluded:
            self.excluded["csi1"] = dict(since_ns=t, reason=shift["message"])
            actions.append(dict(t_ns=int(t), action="EXCLUDE_CSI_FROM_ACTIVITY", reason=shift["message"]))
        elif not want and "csi1" in self.excluded:
            del self.excluded["csi1"]
            actions.append(dict(t_ns=int(t), action="RESTORE_CSI",
                                reason="CSI shift cleared" if not shift else "No radar available; CSI is the only fallback"))
        self.actions = (self.actions+actions)[-50:]

        base = track["reliability"] if track else (decision or {}).get("reliability", "NONE")
        reliability, reasons = base, [f"Phase 8 reliability {decision['reliability']}" if decision else "No decision"]
        if track and track.get("csi_only"):
            reasons.append("CSI only: no radar is fresh")
        moved_training = "PLACEMENT_DIFFERS_FROM_TRAINING" in codes
        calibrated_here = calibration and calibration["active"]["version"] > 0 and "MOVED_SINCE_CALIBRATION" not in codes
        already = "PLACEMENT_CHANGED" in ((decision or {}).get("context") or {}).get("flags", [])
        if moved_training and not calibrated_here and already:
            reasons.append("RX board orientation differs from training; Phase 8 already lowered reliability for it")
        elif moved_training and not calibrated_here and reliability not in ("NONE", "LOW"):
            reliability = down(reliability)
            reasons.append("RX board orientation differs from training and no calibration exists at this placement")
        elif moved_training and calibrated_here:
            vac = calibration["active"].get("phase8_vacant_fraction")
            reasons.append("Calibrated at the current placement"+(f"; empty-room check {vac:.0%} VACANT" if vac is not None else "")
                           +"; occupied behaviour there is unverified, so reliability is not raised")
        if "BOARD_HANDLED" in codes and reliability not in ("NONE", "LOW"):
            reliability = down(reliability)
            reasons.append("The RX board was just moved or handled")
        if "MOVED_SINCE_CALIBRATION" in codes and reliability not in ("NONE", "LOW"):
            reliability = down(reliability)
            reasons.append("The RX board moved since the active calibration")

        # Simulated conditions are judged exactly like real ones so a demonstration shows the real response;
        # the output says when any of them is simulated.
        worst = max((SEVERITY.index(a["severity"]) for a in active.values()), default=-1)
        simulated = sorted(a["code"] for a in active.values() if a.get("simulated"))
        if not decision or decision.get("occupancy") == "UNKNOWN":
            status = "FAULT"
        elif worst == 2:
            status = "ATTENTION"
        elif worst == 1 or (decision and decision["mode"] != "FULL"):
            status = "DEGRADED"
        else:
            status = "NOMINAL"

        diagnoses = []
        for a in sorted(active.values(), key=lambda a: -SEVERITY.index(a["severity"])):
            if a["severity"] == "info" and a["code"].startswith(("LIGHTS", "LIGHTING")):
                continue
            diagnoses.append(dict(code=a["code"], severity=a["severity"], finding=a["message"],
                                  impact=impact(a["code"], decision), action=a["recommendation"],
                                  simulated=a.get("simulated", False), since_s=a.get("age_s")))
        recs = []
        if moved_training and not calibrated_here:
            recs.append("Run a guided calibration with the room empty, or return the RX board to its original placement.")
        for d in diagnoses:
            if d["severity"] != "info" and d["action"] not in recs:
                recs.append(d["action"])
        if track and track["state"] == "EXITING" and track.get("partial_exit"):
            recs.append("Exit in progress: one radar lost the person while the other still sees a target. Vacancy is "
                        "confirmed only when every radar clears.")
        used = [s for s in (decision or {}).get("available", []) if s not in self.excluded]
        fallback = dict(mode=(decision or {}).get("mode", "UNAVAILABLE"), occupancy_sensors=[s for s in used if s != "csi1"]
                        or (["csi1"] if "csi1" in used else []), activity_sensors=used,
                        excluded=[dict(sensor=s, **v) for s, v in self.excluded.items()],
                        missing=(decision or {}).get("missing", []), auto_fallback=self.auto_fallback,
                        rule="Any fresh radar decides occupancy; CSI decides only when no radar is available")
        return dict(status=status, headline=headline(status, track, decision, reliability, mode)
                    + (" Includes SIMULATED conditions." if simulated else ""), simulated_conditions=simulated,
                    reliability=reliability, reliability_reasons=reasons, fallback=fallback,
                    diagnoses=diagnoses, recommendations=recs[:6], explanation=explain(track, decision, self.excluded),
                    actions=self.actions[-10:], new_actions=actions,
                    basis="Deterministic supervisory rules; advice except the CSI activity exclusion")


def impact(code, decision):
    base = code.split(":")[0]
    return dict(
        STREAM_STALE="That sensor is excluded; the engine uses the remaining sensors",
        STREAM_MISSING="Simulated loss; the engine uses the remaining sensors",
        STREAM_SLOW="Fewer samples per window; decisions may become UNKNOWN for that sensor",
        NO_RADAR="Occupancy falls back to Wi-Fi CSI alone (low trust)",
        LINK="Sensors on that board are unavailable until it reconnects",
        PLACEMENT_DIFFERS_FROM_TRAINING="Models were trained at a different placement; reliability is reduced",
        MOVED_SINCE_CALIBRATION="References from the active calibration no longer match",
        BOARD_HANDLED="Decisions right after handling may be unreliable",
        VIBRATION="CSI motion evidence is ignored for activity",
        CSI_SHIFT="CSI activity evidence may be unreliable"+(
            "; CSI is the only occupancy source" if decision and decision.get("mode") == "CSI_ONLY" else ""),
        CSI_FROZEN="CSI features carry no motion information",
        NO_DECISION="Room state is UNKNOWN",
        RADAR_DISAGREEMENT="None: one radar detecting a person is enough for OCCUPIED",
        STATIC_RETURN="Can delay vacancy or cause a false entry after the recover time",
    ).get(base, "Context only")


def headline(status, track, decision, reliability, mode):
    if status == "FAULT":
        return "No sensor data fresh enough: room state UNKNOWN."
    state = track["state"] if track else decision["occupancy"]
    text = dict(VACANT="Room vacant", ENTERING="Someone appears to be entering", OCCUPIED="Room occupied",
                EXITING="Occupant appears to be leaving", UNKNOWN="Room state unknown")[state]
    tail = {"NOMINAL": "all sensors healthy", "DEGRADED": "running degraded", "ATTENTION": "needs attention"}[status]
    return f"{text} ({reliability.lower()} reliability, {tail})."


def explain(track, decision, excluded):
    out = []
    if track:
        out.append(f"Tracker {track['state']}: {track['basis']}.")
        engaged = [NAMES[r] for r, d in (track.get("radars") or {}).items() if d and d["engaged"]]
        released = [NAMES[r] for r, d in (track.get("radars") or {}).items() if d and d["released"]]
        boundary = [NAMES[r] for r, d in (track.get("radars") or {}).items() if d and d.get("boundary")]
        if engaged:
            out.append("Holding a person now: "+", ".join(engaged)+".")
        if released:
            out.append("Released after holding a person: "+", ".join(released)+".")
        if boundary:
            out.append("Discounted as a calibrated boundary return: "+", ".join(boundary)+".")
    if decision:
        out += decision.get("explanation", [])[:4]
    if excluded:
        out.append("Supervisor excluded "+", ".join(NAMES[s] for s in excluded)+" from the activity vote.")
    return out
