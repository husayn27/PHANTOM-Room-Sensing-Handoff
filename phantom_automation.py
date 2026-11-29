"""Phase 9 building automation simulator. SIMULATED: no real device is ever controlled.

Lighting, HVAC and security follow the tracker with conservative rules: nothing switches off on UNKNOWN,
low reliability doubles every vacancy delay, and entry, exiting and occupied states all count as occupied.
Loads are assumed round numbers for illustration, so energy figures are illustrative too.
"""
NS = 1_000_000_000
TIMESCALES = dict(
    live=dict(light_off_s=120., hvac_setback_s=600., arm_s=1800., alert_hold_s=60.),
    demo=dict(light_off_s=5., hvac_setback_s=12., arm_s=20., alert_hold_s=10.))
LOADS_W = dict(light_on=60., light_dim=25., light_off=0., hvac_comfort=1200., hvac_setback=400.)
OCCUPIED_LIKE = ("ENTERING", "OCCUPIED", "EXITING")


class Simulator:
    def __init__(self, timescale="live"):
        self.set_timescale(timescale)
        self.reset()

    def set_timescale(self, timescale):
        if timescale not in TIMESCALES:
            raise ValueError("Timescale must be live or demo")
        self.timescale, self.cfg = timescale, TIMESCALES[timescale]

    def reset(self):
        self.devices = dict(lighting=dict(state="ON", since_ns=None, reason="Initial state"),
                            hvac=dict(state="COMFORT", since_ns=None, reason="Initial state"),
                            security=dict(state="DISARMED", since_ns=None, reason="Initial state"))
        self.vacant_since = self.last_t = None
        self.commands = []
        self.energy = dict(actual_wh=0., always_on_wh=0.)
        self.alerts = 0

    def set(self, t, device, state, reason):
        d = self.devices[device]
        if d["state"] == state:
            return None
        cmd = dict(t_ns=int(t), device=device, from_state=d["state"], state=state, reason=reason, simulated=True)
        d.update(state=state, since_ns=t, reason=reason)
        self.commands.append(cmd)
        self.commands = self.commands[-200:]
        return cmd

    def update(self, t, track, decision, anomalies=None, supervisor=None):
        c, new = self.cfg, []
        state = track["state"] if track else "UNKNOWN"
        reliability = (supervisor or {}).get("reliability") or (track or {}).get("reliability", "NONE")
        scale = 2. if reliability in ("LOW", "NONE") else 1.
        codes = {a["code"] for a in (anomalies or {}).get("active", [])}
        if self.last_t is not None:
            dt = min((t-self.last_t)/NS, 5.)/3600
            light = dict(ON=LOADS_W["light_on"], DIM=LOADS_W["light_dim"], OFF=0.)[self.devices["lighting"]["state"]]
            hvac = LOADS_W["hvac_comfort" if self.devices["hvac"]["state"] == "COMFORT" else "hvac_setback"]
            self.energy["actual_wh"] += (light+hvac)*dt
            self.energy["always_on_wh"] += (LOADS_W["light_on"]+LOADS_W["hvac_comfort"])*dt
        self.last_t = t
        dark = "LIGHTS_OFF" in ((decision or {}).get("context") or {}).get("flags", [])
        if state in OCCUPIED_LIKE:
            self.vacant_since = None
            new.append(self.set(t, "lighting", "ON", f"Tracker {state}"+(" (room dark)" if dark else "")))
            new.append(self.set(t, "hvac", "COMFORT", f"Tracker {state}"))
            entered = any(e["kind"] in ("ENTRY", "RESUMED") for e in (track or {}).get("events", []))
            if self.devices["security"]["state"] == "ARMED_AWAY" and (entered or state == "OCCUPIED"):
                self.alerts += 1
                new.append(self.set(t, "security", "ALERT", "Occupancy detected while armed (simulated intrusion alert)"))
        elif state == "VACANT":
            self.vacant_since = self.vacant_since or t
            gone = (t-self.vacant_since)/NS
            if gone >= c["light_off_s"]*scale:
                new.append(self.set(t, "lighting", "OFF", f"Vacant for {c['light_off_s']*scale:.0f} s"))
            elif gone >= c["light_off_s"]*scale/2 and self.devices["lighting"]["state"] == "ON":
                new.append(self.set(t, "lighting", "DIM", "Vacant; dimming before switching off"))
            if gone >= c["hvac_setback_s"]*scale:
                new.append(self.set(t, "hvac", "SETBACK", f"Vacant for {c['hvac_setback_s']*scale:.0f} s"))
            if gone >= c["arm_s"]*scale and self.devices["security"]["state"] == "DISARMED":
                new.append(self.set(t, "security", "ARMED_AWAY", f"Vacant for {c['arm_s']*scale:.0f} s"))
        else:
            self.vacant_since = None
        sec = self.devices["security"]
        if sec["state"] == "ALERT" and t-sec["since_ns"] >= c["alert_hold_s"]*NS:
            new.append(self.set(t, "security", "DISARMED", "Simulated occupant disarmed after the alert"))
        if "BOARD_HANDLED" in codes and sec["state"] == "ARMED_AWAY":
            self.alerts += 1
            new.append(self.set(t, "security", "ALERT", "Sensor board handled while armed (simulated tamper alert)"))
        saved = self.energy["always_on_wh"]-self.energy["actual_wh"]
        return dict(devices={k: dict(v, age_s=None if v["since_ns"] is None else round((t-v["since_ns"])/NS, 1))
                             for k, v in self.devices.items()},
                    new_commands=[x for x in new if x], commands=self.commands[-30:], timescale=self.timescale,
                    delays_s={k: v*scale for k, v in c.items()}, reliability_scale=scale,
                    energy=dict(actual_wh=round(self.energy["actual_wh"], 2), always_on_wh=round(self.energy["always_on_wh"], 2),
                                saved_fraction=round(saved/self.energy["always_on_wh"], 3) if self.energy["always_on_wh"] else None,
                                loads_w=LOADS_W, basis="Assumed loads; illustrative only"),
                    alerts=self.alerts, status="SIMULATED",
                    rule="Nothing switches off on UNKNOWN; low reliability doubles vacancy delays")
