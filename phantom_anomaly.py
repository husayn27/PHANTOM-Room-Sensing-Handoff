"""Phase 9 anomaly and tamper monitoring. Exploratory; thresholds come from the phase 7 recordings only.

Checks run on the same receipt buffers as the engine and never change occupancy by themselves:
orientation versus the training placement and the active calibration, abrupt board movement, vibration,
CSI distribution shift (RSSI and normalized spectrum shape), frozen CSI, stream staleness and rate, link
state, long radar disagreement and motionless radar returns while the room is vacant.

Natural variation in the 13 accepted recordings (10 s windows): |RSSI - reference| <= 2.4 dB, CSI band-shape
z <= 1.37, accelerometer magnitude std over 2 s <= 0.033 m/s2, tilt <= 0.42 degrees. Thresholds sit well above
those values. Nothing here has been validated against real tampering.
"""
import numpy as np

from phantom_five import RATES

SEVERITY = ("info", "warning", "critical")
LABELS = dict(radar1="Radar 1", radar2="Radar 2", csi1="Wi-Fi CSI", accelerometer1="Accelerometer", light1="Light")
NS = 1_000_000_000
ANOMALY = dict(stale_s=2., rate_fraction=.6, tilt_deg=2., tilt_hold_s=3., jolt_deg=5., jolt_m_s2=2., jolt_latch_s=30.,
               vibration_std=.08, vibration_hold_s=1., csi_window_s=10., csi_min_packets=20, rssi_warn_db=6.,
               rssi_critical_db=10., shape_warn_z=3., shape_critical_z=5., csi_hold_s=5., frozen_packets=5,
               disagree_hold_s=15., static_return_hold_s=10., clear_s=5., warmup_s=4.)
TAMPERS = dict(
    tilt=("accelerometer1", "SIMULATED: RX board slowly tilting (0.4 degrees per second, up to 8 degrees)"),
    jolt=("accelerometer1", "SIMULATED: RX board knocked and left turned 10 degrees"),
    vibration=("accelerometer1", "SIMULATED: vibration on the RX board"),
    csi_shift=("csi1", "SIMULATED: Wi-Fi link changed (RSSI 14 dB lower, spectrum reshaped)"),
    csi_frozen=("csi1", "SIMULATED: Wi-Fi CSI spectrum frozen (receiver stuck)"))


def angle(u, v):
    u, v = np.asarray(u, float), np.asarray(v, float)
    return float(np.degrees(np.arccos(np.clip(u@v/max(np.linalg.norm(u)*np.linalg.norm(v), 1e-9), -1, 1))))


def csi_profile(points):
    """RSSI and 8-band gain-normalized spectrum shape; the same normalization as the phase 8 CSI expert."""
    v = [p["values"] for p in points if p.get("values")]
    if not v:
        return None
    a = np.array([x["spectrum"] for x in v], float)
    n = a/np.maximum(a.mean(1, keepdims=True), 1e-6)
    bands = n.reshape(len(n), 8, -1).mean(2)
    r = np.array([x["rssi"] for x in v], float)
    return dict(packets=len(v), rssi_mean=float(r.mean()), rssi_std=float(r.std()), bands_mean=bands.mean(0).tolist(),
                bands_std=np.maximum(bands.std(0), 1e-3).tolist())


def window(points, lo, hi):
    return [p for p in points if lo < p["host_ns"] <= hi and p.get("values") is not None]


def turned(xyz, degrees):
    a = np.radians(degrees)
    x, y, z = xyz
    return [x*np.cos(a)-y*np.sin(a), x*np.sin(a)+y*np.cos(a), z]


def tamper(points, kind, start_ns):
    """SIMULATED tampering on in-memory copies of samples at or after start_ns. Deterministic in data time, so
    overlapping windows see the same modified samples."""
    if kind not in TAMPERS:
        raise ValueError("Unknown tamper simulation")
    sensor = TAMPERS[kind][0]
    out = dict(points)
    src, mod = points.get(sensor, []), []
    frozen = next((p["values"] for p in reversed(src) if p["host_ns"] < start_ns and p.get("values")), None)
    for p in src:
        if p["host_ns"] < start_ns or not p.get("values"):
            mod.append(p)
            continue
        s, v = (p["host_ns"]-start_ns)/NS, p["values"]
        if kind in ("tilt", "jolt", "vibration"):
            xyz = list(v["xyz_m_s2"])
            if kind == "tilt":
                xyz = turned(xyz, min(8., .4*s))
            elif kind == "jolt":
                xyz = turned(xyz, 10.)
                if s < .5:
                    xyz = [c*(1.6 if int(s*10) % 2 else .5) for c in xyz]
            else:
                g = np.asarray(xyz)/max(np.linalg.norm(xyz), 1e-9)
                xyz = (np.asarray(xyz)+.25*np.sin(2*np.pi*3.7*s)*g).tolist()
            mod.append(dict(p, values=dict(v, xyz_m_s2=[float(c) for c in xyz])))
        elif kind == "csi_shift":
            spec = np.asarray(v["spectrum"], float)
            shape = 1+.6*np.sin(np.linspace(0, 2*np.pi, len(spec)))
            mod.append(dict(p, values=dict(v, rssi=v["rssi"]-14, spectrum=(spec*shape).tolist())))
        else:
            frozen = frozen or v
            mod.append(dict(p, values=dict(frozen)))
    out[sensor] = mod
    return out


class Monitor:
    """Stateful checks with hold and clear times. reference: training baseline; baseline: active calibration."""

    def __init__(self, reference, baseline=None, cfg=None):
        self.cfg = dict(ANOMALY, **(cfg or {}))
        self.reference = reference
        self.baseline = baseline or reference
        self.reset()

    def reset(self):
        self.pending, self.active, self.log = {}, {}, []
        self.jolt_until = self.first_ns = None

    def set_baseline(self, baseline):
        self.baseline = baseline
        for code in ("MOVED_SINCE_CALIBRATION", "CSI_SHIFT"):
            self.active.pop(code, None)
            self.pending.pop(code, None)

    def conditions(self, t, points, decision, track, links, mask, simulated=()):
        c, out = self.cfg, {}
        fake = set(mask) | set(simulated)

        def add(code, severity, sensor, message, recommendation, onset_ns=None, **evidence):
            out[code] = dict(code=code, severity=severity, sensor=sensor, message=message,
                             recommendation=recommendation, evidence=evidence, onset_ns=onset_ns,
                             simulated=bool(sensor in fake) if sensor else False)
        stale = []
        for sid, rate in RATES.items():
            recent = window(points.get(sid, []), t-5*NS, t)
            last = recent[-1]["host_ns"] if recent else None
            age = None if last is None else (t-last)/NS
            if sid in mask:
                stale.append(sid)
                add(f"STREAM_MISSING:{sid}", "warning", sid, f"{LABELS[sid]} unavailable (SIMULATED)",
                    "Clear the simulation to restore the stream")
            elif age is None or age > c["stale_s"]:
                stale.append(sid)
                add(f"STREAM_STALE:{sid}", "warning", sid,
                    f"{LABELS[sid]} has sent no usable data for "+("over 5 s" if age is None else f"{age:.1f} s"),
                    "Check the board's USB cable and power; the engine excludes this sensor until data returns",
                    age_s=age)
            elif len(recent)/5 < c["rate_fraction"]*rate:
                add(f"STREAM_SLOW:{sid}", "info", sid,
                    f"{LABELS[sid]} at {len(recent)/5:.1f} Hz, expected {rate:.0f} Hz",
                    "Possible USB or Wi-Fi congestion; watch for further loss", rate_hz=len(recent)/5, expected_hz=rate)
        if "radar1" in stale and "radar2" in stale:
            add("NO_RADAR", "critical", None,
                "No radar data, and Wi-Fi CSI is unavailable too" if "csi1" in stale else
                "No radar data: occupancy depends on Wi-Fi CSI alone (low trust)",
                "Restore at least one radar" if "csi1" in stale else
                "Restore at least one radar; treat CSI-only occupancy as advisory")
        for board, link in (links or {}).items():
            if link.get("state") and link["state"] != "connected":
                state_ns = link.get("onset_ns", link.get("state_ns"))
                add(f"LINK:{board}", "critical", board, f"{link.get('board', board)} link {link['state']}",
                    "The collector reconnects automatically; check the USB connection if this persists",
                    onset_ns=state_ns if isinstance(state_ns, int) and state_ns <= t else None,
                    last_fault=link.get("last_fault"))
        accel = window(points.get("accelerometer1", []), t-2*NS, t) if "accelerometer1" not in mask else []
        if len(accel) >= 10:
            a = np.array([p["values"]["xyz_m_s2"] for p in accel], float)
            g = a.mean(0)
            tilt = angle(g, self.reference["gravity_m_s2"])
            if tilt > c["tilt_deg"]:
                add("PLACEMENT_DIFFERS_FROM_TRAINING", "warning", "accelerometer1",
                    f"RX board orientation is {tilt:.1f} degrees from the training placement",
                    "Models were trained at the original placement; restore it, or run a guided calibration and "
                    "treat decisions as reduced reliability", tilt_deg=tilt)
            if self.baseline is not self.reference and self.baseline.get("gravity_m_s2"):
                moved = angle(g, self.baseline["gravity_m_s2"])
                if moved > c["tilt_deg"]:
                    add("MOVED_SINCE_CALIBRATION", "warning", "accelerometer1",
                        f"RX board moved {moved:.1f} degrees since the active calibration",
                        "Run a new guided calibration with the room empty", tilt_deg=moved)
            mag = np.linalg.norm(a, axis=1)
            if mag.std() > c["vibration_std"]:
                add("VIBRATION", "warning", "accelerometer1", f"Vibration on the RX board (std {mag.std():.3f} m/s2)",
                    "CSI motion evidence is ignored while this lasts; check for fans, footsteps or handling",
                    std_m_s2=float(mag.std()))
            before = window(points.get("accelerometer1", []), t-4*NS, t-3*NS)
            jump = angle(a[-10:].mean(0), np.mean([p["values"]["xyz_m_s2"] for p in before], 0)) if len(before) >= 5 else 0.
            spike = float(np.abs(mag-np.linalg.norm(self.reference["gravity_m_s2"])).max())
            if jump > c["jolt_deg"] or spike > c["jolt_m_s2"]:
                self.jolt_until = t+int(c["jolt_latch_s"]*NS)
                self.jolt = dict(turn_deg=jump, spike_m_s2=spike)
        if self.jolt_until and t <= self.jolt_until:
            add("BOARD_HANDLED", "critical", "accelerometer1",
                f"RX board was moved or handled (turned {self.jolt['turn_deg']:.1f} degrees, "
                f"peak deviation {self.jolt['spike_m_s2']:.1f} m/s2)",
                "Possible tampering or an accidental bump; confirm the placement", **self.jolt)
        csi = window(points.get("csi1", []), t-int(c["csi_window_s"]*NS), t) if "csi1" not in mask else []
        if len(csi) >= c["csi_min_packets"] and self.baseline.get("csi"):
            prof, ref = csi_profile(csi), self.baseline["csi"]
            d_rssi = prof["rssi_mean"]-ref["rssi_mean"]
            # An empty-room calibration has a far narrower spread than the training data, which includes people;
            # without this floor an occupant entering after calibration reads as a link shift (z up to 31).
            spread = np.maximum(ref["bands_std"], (self.reference.get("csi") or ref)["bands_std"])
            z = float(np.mean(np.abs(np.array(prof["bands_mean"])-ref["bands_mean"])/spread))
            level = ("critical" if abs(d_rssi) >= c["rssi_critical_db"] or z >= c["shape_critical_z"] else
                     "warning" if abs(d_rssi) >= c["rssi_warn_db"] or z >= c["shape_warn_z"] else None)
            if level:
                add("CSI_SHIFT", level, "csi1",
                    f"Wi-Fi CSI differs from the baseline: RSSI {d_rssi:+.1f} dB, spectrum shape z {z:.1f}",
                    "The Wi-Fi link or room changed (placement, router, furniture). CSI activity evidence may be "
                    "unreliable; recalibrate with the room empty", rssi_delta_db=d_rssi, shape_z=z,
                    rssi_dbm=prof["rssi_mean"])
            spectra = [tuple(p["values"]["spectrum"]) for p in csi[-c["frozen_packets"]:]]
            if len(spectra) == c["frozen_packets"] and len(set(spectra)) == 1:
                add("CSI_FROZEN", "warning", "csi1", "Wi-Fi CSI spectrum repeats exactly",
                    "Receiver firmware may be stuck; power-cycle the RX board if it persists")
        if decision is None or decision.get("occupancy") == "UNKNOWN":
            add("NO_DECISION", "critical", None, "No occupancy decision: no radar or CSI data fresh enough",
                "Check both boards; the room state is UNKNOWN rather than assumed empty")
        elif decision["disagreement"]["radars"]:
            seen = [r for r in ("radar1", "radar2") if (decision["experts"][r]["p_occupied"] or 0) >= .5]
            add("RADAR_DISAGREEMENT", "info", None,
                f"{LABELS[seen[0]] if seen else 'One radar'} detects a person the other radar does not",
                "Expected when the person is outside one radar's coverage; one radar is enough for OCCUPIED")
        if track and track["state"] == "VACANT":
            for r, d in (track.get("radars") or {}).items():
                if d and d["energy"] >= 90 and d["still_s"] >= 1:
                    add(f"STATIC_RETURN:{r}", "info", r,
                        f"{LABELS[r]} holds a motionless return at {d['distance_m']:.1f} m while the room is vacant"
                        +(" (inside the calibrated boundary band)" if d.get("boundary") else ""),
                        "Likely a return from outside the room (for example the doorway) or static clutter; consider "
                        "re-aiming that radar or calibrating its boundary band", distance_m=d["distance_m"])
        for f in (decision or {}).get("context", {}).get("flags", []):
            if f in ("LIGHTS_OFF", "LIGHTING_CHANGING"):
                add(f, "info", "light1", "Lights off" if f == "LIGHTS_OFF" else "Lighting is changing",
                    "Context only; light never votes on occupancy")
        return out

    def hold_for(self, code):
        c = self.cfg
        base = code.split(":")[0]
        return dict(PLACEMENT_DIFFERS_FROM_TRAINING=c["tilt_hold_s"], MOVED_SINCE_CALIBRATION=c["tilt_hold_s"],
                    VIBRATION=c["vibration_hold_s"], CSI_SHIFT=c["csi_hold_s"], RADAR_DISAGREEMENT=c["disagree_hold_s"],
                    STATIC_RETURN=c["static_return_hold_s"]).get(base, 0.)

    def update(self, t, points, decision, track=None, links=None, mask=(), simulated=()):
        """simulated: sensors whose data is SIMULATED (tamper injection); their anomalies are labeled."""
        now = self.conditions(t, points, decision, track, links, set(mask), simulated)
        self.first_ns = self.first_ns if self.first_ns is not None else t
        # The first window after a start or replay restart has no history yet; nothing is raised while warming up.
        warming = t-self.first_ns < self.cfg["warmup_s"]*NS
        if warming:
            now = {}
        events = []
        for code, a in now.items():
            if code in self.active:
                self.active[code].update(a, last_ns=t, clear_since=None)
                continue
            first = self.pending.setdefault(code, t)
            if t-first >= self.hold_for(code)*NS:
                since = first if a["onset_ns"] is None else min(first, a["onset_ns"])
                self.active[code] = dict(a, since_ns=since, last_ns=t, clear_since=None)
                self.pending.pop(code, None)
                events.append(dict(kind="RAISED", t_ns=int(t),
                                   **{k: a[k] for k in ("code", "severity", "message", "simulated")}))
        for code in list(self.pending):
            if code not in now:
                del self.pending[code]
        for code in list(self.active):
            if code in now:
                continue
            a = self.active[code]
            a["clear_since"] = a["clear_since"] or t
            if t-a["clear_since"] >= self.cfg["clear_s"]*NS or code.startswith(("STREAM_MISSING", "NO_DECISION")):
                del self.active[code]
                events.append(dict(kind="CLEARED", t_ns=int(t), code=code, severity=a["severity"], message=a["message"]))
        self.log.extend(events)
        self.log = self.log[-200:]
        active = sorted(self.active.values(), key=lambda a: (-SEVERITY.index(a["severity"]), a["code"]))
        return dict(active=[dict(a, age_s=round((t-a["since_ns"])/NS, 1), clearing=a["clear_since"] is not None)
                            for a in active], events=events, warming_up=warming,
                    worst=active[0]["severity"] if active else None,
                    basis="Thresholds from the phase 7 recordings only; not validated against real tampering")
