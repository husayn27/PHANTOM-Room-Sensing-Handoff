"""Phase 10 stabilized spatial estimate: robust per-radar range tracking and an activity-aware zone. ESTIMATED.

Why the phase 9 zone jumped while a person stood still (measured on the four recorded STATIONARY trials and two live
acquisitions; details and numbers in PHASE10_RESULTS.md):
- Phase 9 drew a fixed 0.75 m ring at the LD2410C "detection distance". That value behaves like a smoothed output
  inside the radar: when the stationary target hops to a competing reflector, it ramps there and back over 2-3 s
  and passes through ranges where nothing is.
- The stationary-target distance itself hops between the person and competing reflectors (up to 25 hops of 0.75 m
  or more in a 26 s still trial, one hop held for 4.5 s). Readings on exact 0.75 m gate multiples were outliers 27%
  of the time against 5% for other readings. Live, the radars also reported 0.3 m near-field returns and frames
  with no target.
- The zone was recomputed from scratch every 0.4 s with no memory, so it flipped whenever the ring crossed a zone
  boundary, and it switched between the intersection of both rings and their union when the rings stopped meeting.

This module keeps the phase 9 estimate untouched (it is shown side by side as the raw view) and adds:
1. Measurement cleaning per frame: stationary and moving target ranges only when the radar flags that target and its
   energy is meaningful; gate-multiple readings, gate-0 (near-field) readings and returns inside calibrated empty-room
   bands get less weight and a wider spread. The detection distance is not used.
2. A range tracker per radar: one confirmed track plus competing candidate hypotheses. A measurement far from the
   track becomes a candidate; a candidate replaces the track only after it has been supported for an
   activity-dependent time while the track lost support. While both are supported the output is a two-component
   mixture, so ambiguity is drawn as two lobes or a broad region instead of a jump.
3. Activity modes from the phase 8 label, the phase 9 tracker state and a fast motion cue: STILL (slow drift, 6 s to
   switch range, 3 s zone dwell), SETTLING, and MOVING (1.5 m/s, 0.6 s to switch, 0.6 s dwell).
4. A probability map over the room from both radars' range distributions, a credible region, and a zone decision with
   dwell and hysteresis. The map is recomputed every decision; only the zone label needs sustained evidence.

Range only, no angle: the zone is coarse, the layout is ILLUSTRATIVE, and nothing here counts people (one target is
tracked per radar).
"""
from collections import deque
import math

import numpy as np

import phantom_spatial as S

NS = 1_000_000_000
RADARS = ("radar1", "radar2")
MEASURE = dict(min_energy=15., sigma_m=.15, gate_value_sigma_m=.35, gate_value_weight=.4, near_m=.75,
               near_sigma_m=.35, near_weight=.5, band_weight=.5, conflict_m=.75, conflict_weight=.3, max_m=6.)
TRACK = dict(gate_k=3., merge_m=.45, sigma_floor_m=.04, sigma_max_m=1.5, coast_after_s=1., coast_speed_m_s=.3,
             confirm_s=.6, confirm_support=.5, switch_support=.6, lead_margin=.3, ambiguous_support=.35,
             ambiguous_weight=.1, acquire_sigma_m=.3, alive_weight=.35, support_s=2., max_candidates=3, history_s=10.,
             persist_s=2., persist_rate=.8)
# Channel weights: while someone stands still the stationary-target range sits on the person and the moving-target
# range (micro-motion, lower energy) has long tails; while someone walks the moving-target range follows them and the
# stationary-target range often holds a far static reflector (median 4.0-4.5 m at energy 100 in all three walking
# trials, against 1.5-2.2 m for the moving target). When the two disagree by more than a gate in one frame, the
# channel the activity does not prefer is discounted further (one person is assumed).
# STILL holds a range for 6 s of sustained contrary evidence: a real move needs walking, which leaves STILL within
# about a second, while a competing reflection held the stationary channel for up to 4.5 s in a still trial.
# persist: a discounted reading present on nearly every frame may confirm a track. Not while walking, when the far
# stationary ghost is exactly such a reading and the moving-target range confirms the person within a second.
MODES = dict(STILL=dict(speed_m_s=.1, switch_s=6., lost_s=10., dwell_s=3., stationary_weight=1., moving_weight=.6,
                        prefer="stationary", track_prior=1., persist=True),
             SETTLING=dict(speed_m_s=.6, switch_s=1.5, lost_s=4., dwell_s=1.5, stationary_weight=.8,
                           moving_weight=.8, prefer=None, track_prior=.5, persist=True),
             MOVING=dict(speed_m_s=1.5, switch_s=.6, lost_s=2., dwell_s=.6, stationary_weight=.3, moving_weight=1.,
                         prefer="moving", track_prior=.2, persist=False))
ACTIVITY = dict(fast_window_s=1., fast_energy=80., fast_fraction=.8, settle_s=2., fresh_s=.6)
SPACE = dict(range_res_m=.2, eps=.03, outside_prior=.3, clear_weight=.6, single_zone=.55, pair_zone=.75,
             keep_zone=.4, keep_margin=.2, keep_pair=.6, outside_zone=.5, credible=.8, inconsistent=.05,
             cell_floor=.02)


def config():
    return dict(measure=dict(MEASURE), track=dict(TRACK), modes={k: dict(v) for k, v in MODES.items()},
                activity=dict(ACTIVITY), space=dict(SPACE))


def target_bits(values):
    """LD2410C target state: bit 0 moving target, bit 1 stationary target (from the flags if the byte is absent)."""
    s = values.get("reported_target_state")
    if s is None:
        return (1 if values.get("moving_target") else 0) | (2 if values.get("stationary_target") else 0)
    return int(s)


def measurements(values, bands=(), cfg=MEASURE, mode=MODES["SETTLING"]):
    """Range candidates in one LD2410C frame as (range_m, weight, sigma_m, kind, flag)."""
    state = target_bits(values)
    out = []
    for kind, bit, dk, ek in (("stationary", 2, "stationary_distance_cm", "stationary_energy"),
                              ("moving", 1, "moving_distance_cm", "moving_energy")):
        if not state & bit:
            continue
        d, e = values.get(dk), float(values.get(ek) or 0)
        if d is None or e < cfg["min_energy"] or d <= 0 or d/100 > cfg["max_m"]:
            continue
        r, w, s, flag = d/100, min(1., e/100)*mode[kind+"_weight"], cfg["sigma_m"], None
        if r < cfg["near_m"]:
            w, s, flag = w*cfg["near_weight"], cfg["near_sigma_m"], "near"
        elif int(d) % 75 == 0:
            w, s, flag = w*cfg["gate_value_weight"], cfg["gate_value_sigma_m"], "gate"
        if kind == "stationary" and any(a <= r <= b for a, b in bands):
            w, flag = w*cfg["band_weight"], "band"
        out.append((r, w, s, kind, flag))
    prefer = mode.get("prefer")
    if prefer and len(out) == 2 and abs(out[0][0]-out[1][0]) > cfg["conflict_m"]:
        out = [x if x[3] == prefer else (x[0], x[1]*cfg["conflict_weight"], x[2], x[3], x[4] or "conflict")
               for x in out]
    return out


class Hypothesis:
    __slots__ = ("mu", "var", "born", "last", "hits", "lead", "confirmed")

    def __init__(self, z, sigma, t):
        self.mu, self.var, self.born, self.last, self.hits = z, sigma*sigma, t, t, deque()
        self.lead = self.confirmed = None

    def support(self, t, span_s, frames, since_birth=False):
        """Mean hit weight per radar frame over the last span_s. With since_birth only frames after this hypothesis
        appeared count, so a new range hit on every frame can take the lead at once (it must then hold it)."""
        lo = max(t-span_s*NS, self.born-1) if since_birth else t-span_s*NS
        n = sum(1 for f in frames if f > lo)
        # fsum: the built-in float sum changed in Python 3.12, and supports are compared with thresholds, so the Pi
        # (Python 3.11) must add up exactly as the Mac does.
        return math.fsum(w for ht, w in self.hits if ht > lo)/n if n else 0.

    def as_dict(self, t, frames, cfg):
        return dict(range_m=round(self.mu, 3), sigma_m=round(math.sqrt(self.var), 3),
                    support=round(self.support(t, cfg["support_s"], frames), 2),
                    age_s=round((t-self.born)/NS, 1), unsupported_s=round((t-self.last)/NS, 1))


class RangeTracker:
    """One radar: a confirmed range track plus competing candidates, updated once per radar frame."""

    def __init__(self, cfg=None, measure=None):
        self.cfg, self.measure = dict(TRACK, **(cfg or {})), dict(MEASURE, **(measure or {}))
        self.track, self.candidates, self.frames = None, [], deque()
        self.t, self.switches, self.last_measurements = None, 0, []

    def update(self, t, values, mode="SETTLING", bands=(), modes=MODES):
        c, m = self.cfg, modes[mode]
        dt = 0. if self.t is None else max(0., min((t-self.t)/NS, 1.))
        self.t = t
        vmax = c["sigma_max_m"]**2
        for h in self.hypotheses():
            speed = m["speed_m_s"]
            if (t-h.last)/NS > c["coast_after_s"]:
                speed = max(speed, c["coast_speed_m_s"])
            h.var = min(h.var+(speed*dt)**2, vmax)
        self.frames.append(t)
        while self.frames and self.frames[0] < t-c["history_s"]*NS:
            self.frames.popleft()
        z = measurements(values, bands, self.measure, m) if values else []
        self.last_measurements = z
        assigned = {}
        for r, w, s, kind, flag in z:
            h = self.associate(r, s, t)
            if h is not None:
                assigned.setdefault(id(h), (h, []))[1].append((r, w, s))
        for h, zs in assigned.values():
            for r, w, s in zs:
                k = h.var/(h.var+s*s/max(w, 1e-3))
                h.mu += k*(r-h.mu)
                h.var = max(h.var*(1-k), c["sigma_floor_m"]**2)
            w = min(1., math.fsum(w for _, w, _ in zs))
            h.hits.append((t, w))
            # Heavily discounted readings (a far stationary ghost while walking) must not keep a hypothesis alive.
            if w >= c["alive_weight"]:
                h.last = t
        for h in self.hypotheses():
            while h.hits and h.hits[0][0] < t-c["history_s"]*NS:
                h.hits.popleft()
        self.candidates = [h for h in self.candidates if t-h.last <= m["lost_s"]*NS]
        self.promote(t, m)

    def hypotheses(self):
        return ([self.track] if self.track else [])+self.candidates

    def associate(self, r, s, t):
        c = self.cfg
        if self.track and abs(r-self.track.mu) <= c["gate_k"]*math.sqrt(self.track.var+s*s):
            return self.track
        near = [h for h in self.candidates if abs(r-h.mu) <= max(c["merge_m"], c["gate_k"]*math.sqrt(h.var+s*s))]
        if near:
            return min(near, key=lambda h: abs(r-h.mu))
        if len(self.candidates) < c["max_candidates"]:
            h = Hypothesis(r, s, t)
            self.candidates.append(h)
            return h
        weakest = min(self.candidates, key=lambda h: h.support(t, c["support_s"], self.frames))
        self.candidates.remove(weakest)
        h = Hypothesis(r, s, t)
        self.candidates.append(h)
        return h

    def promote(self, t, m):
        c = self.cfg
        if self.track is None:
            ready = [h for h in self.candidates if t-h.born >= c["confirm_s"]*NS and
                     (h.support(t, c["confirm_s"], self.frames) >= c["confirm_support"] or
                      (m.get("persist") and self.persistent(h, t)))]
            if ready:
                self.track = max(ready, key=lambda h: h.support(t, c["confirm_s"], self.frames))
                self.candidates.remove(self.track)
                self.track.confirmed, self.track.lead = t, None
            return
        sup = lambda h: h.support(t, c["support_s"], self.frames)
        ft = sup(self.track)
        for h in self.candidates:
            f = h.support(t, c["support_s"], self.frames, since_birth=True)
            h.lead = (h.lead or t) if f >= c["switch_support"] and f-ft >= c["lead_margin"] else None
        lost = t-self.track.last > m["lost_s"]*NS
        # A rival must lead without a break for switch_s. A track that was young when the rival took the lead has
        # little history behind it, so it is held for at most as long as it had existed by then.
        need = lambda h: min(m["switch_s"], max(c["confirm_s"], (h.lead-self.track.confirmed)/NS))*NS
        ready = [h for h in self.candidates if h.lead is not None and t-h.lead >= need(h)]
        if ready:
            best, old = max(ready, key=sup), self.track
            self.candidates.remove(best)
            self.track, best.confirmed, best.lead = best, t, None
            if not lost:
                old.lead = None
                self.candidates.append(old)
            self.switches += 1
        elif lost:
            self.track = None

    def persistent(self, h, t):
        """Hit on nearly every frame for persist_s. Gate-multiple and near-field readings are discounted because they
        are usually brief hops; one that does not go away is a real range and may confirm despite its low weight."""
        c = self.cfg
        if t-h.born < c["persist_s"]*NS:
            return False
        lo = t-c["persist_s"]*NS
        n = sum(1 for f in self.frames if f > lo)
        return n > 0 and sum(1 for ht, _ in h.hits if ht > lo)/n >= c["persist_rate"]

    def output(self, t, mode=MODES["SETTLING"]):
        """Range distribution as mixture components; None when there is nothing supported to report."""
        c = self.cfg
        sup = lambda h: h.support(t, c["support_s"], self.frames)
        rivals = [(h, sup(h)) for h in self.candidates]
        rivals = [(h, f) for h, f in rivals if f >= c["ambiguous_support"]]
        cands = [h.as_dict(t, self.frames, c) for h in self.candidates]
        if self.track is None:
            if not rivals:
                return None
            # Not confirmed yet: every supported candidate, widened, so a new arrival shows as a broad region at once.
            total = math.fsum(f for _, f in rivals)
            comps = [dict(range_m=h.mu, sigma_m=math.hypot(math.sqrt(h.var), c["acquire_sigma_m"]), weight=f/total)
                     for h, f in rivals]
            k = max(range(len(rivals)), key=lambda i: rivals[i][1])
            return dict(status="ACQUIRING", range_m=round(rivals[k][0].mu, 3), sigma_m=round(comps[k]["sigma_m"], 3),
                        dominant_m=round(rivals[k][0].mu, 3), support=round(rivals[k][1], 2), unsupported_s=0.,
                        components=comps,
                        candidates=cands, switches=self.switches)
        ft = sup(self.track)
        # The track's weight is its recent support plus a temporal prior that depends on activity: while still, a
        # rival with full support and a track with none come out even (two lobes, not a jump); while walking the
        # better-supported range dominates at once.
        total = math.fsum(f for _, f in rivals)
        wt = (mode["track_prior"]+ft)/(mode["track_prior"]+ft+total) if rivals else 1.
        comps = [dict(range_m=self.track.mu, sigma_m=math.sqrt(self.track.var), weight=wt)]
        for h, f in rivals:
            comps.append(dict(range_m=h.mu, sigma_m=math.sqrt(h.var), weight=(1-wt)*f/total))
        unsupported = (t-self.track.last)/NS
        status = "AMBIGUOUS" if 1-wt >= c["ambiguous_weight"] else "COASTING" if unsupported > c["coast_after_s"] \
            else "TRACKING"
        top = max(comps, key=lambda x: x["weight"])
        return dict(status=status, range_m=round(self.track.mu, 3), sigma_m=round(math.sqrt(self.track.var), 3),
                    dominant_m=round(top["range_m"], 3), support=round(ft, 2), unsupported_s=round(unsupported, 1),
                    components=comps, candidates=cands, switches=self.switches)

    def rival(self, t):
        c = self.cfg
        best = max(((h, h.support(t, c["support_s"], self.frames)) for h in self.candidates), key=lambda x: x[1],
                   default=(None, 0.))
        return round(best[0].mu, 3) if best[0] is not None and best[1] >= c["ambiguous_support"] else None


def zone_label(probs, outside, cfg=SPACE, shown=None):
    """Discrete zone decision: one zone, a pair of zones, OUTSIDE or BROAD. With shown, keeps it while plausible."""
    ranked = sorted(probs.items(), key=lambda kv: -kv[1])
    if shown and len(shown) == 1 and shown[0] in probs:
        p = probs[shown[0]]
        if p >= cfg["keep_zone"] and (not ranked or ranked[0][1]-p < cfg["keep_margin"]):
            return shown
    if shown and len(shown) == 2 and all(z in probs for z in shown) and math.fsum(probs[z] for z in shown) >= cfg["keep_pair"] \
            and (not ranked or ranked[0][0] in shown or ranked[0][1] < cfg["single_zone"]):
        return shown
    if outside >= cfg["outside_zone"]:
        return ("OUTSIDE",)
    if ranked and ranked[0][1] >= cfg["single_zone"]:
        return (ranked[0][0],)
    if len(ranked) > 1 and ranked[0][1]+ranked[1][1] >= cfg["pair_zone"]:
        return tuple(sorted((ranked[0][0], ranked[1][0])))
    return ("BROAD",)


def label_text(label):
    if label is None:
        return "No estimate"
    if label == ("OUTSIDE",):
        return "Outside the modelled room"
    if label == ("BROAD",):
        return "Uncertain: broad region"
    return label[0] if len(label) == 1 else "Between "+" and ".join(label)


def raw_label(estimate):
    """The phase 9 estimate as the same kind of label (what its summary text says), for side-by-side metrics."""
    if not estimate:
        return None
    if estimate.get("zone"):
        return (estimate["zone"],)
    p = estimate.get("probabilities") or {}
    if not p:
        return ("OUTSIDE",)
    ranked = sorted(p, key=p.get, reverse=True)
    return tuple(sorted(ranked[:2])) if len(ranked) > 1 else (ranked[0],)


def raw_centroid(estimate):
    cells = (estimate or {}).get("cells") or []
    if not cells:
        return None
    a = np.asarray(cells, float)+S.CELL_M/2
    return float(a[:, 0].mean()), float(a[:, 1].mean())


def count_changes(rows, key, still_only=False):
    """Zone changes and seconds observed over consecutive rows (t_ns, labels..., mode) where both have a label.
    A gap with no label is not a change; with still_only both rows must be in STILL mode."""
    changes, span = 0, 0.
    for a, b in zip(rows, rows[1:]):
        if a[key] is None or b[key] is None or (still_only and not (a["mode"] == b["mode"] == "STILL")):
            continue
        span += (b["t"]-a["t"])/NS
        changes += a[key] != b[key]
    return changes, span


def per_minute(changes, span):
    return None if span < 1 else round(changes/span*60, 1)


class ZoneLog:
    """Recent raw and stabilized zone labels for the dashboard's zone-change counters."""

    def __init__(self, window_s=60.):
        self.window_s, self.rows = window_s, deque()

    def add(self, t, raw, stable, mode):
        self.rows.append(dict(t=t, raw=raw, stable=stable, mode=mode))
        while self.rows and self.rows[0]["t"] < t-self.window_s*NS:
            self.rows.popleft()

    def summary(self):
        rows, out = list(self.rows), dict(window_s=self.window_s)
        for k in ("raw", "stable"):
            c, s = count_changes(rows, k)
            cs, ss = count_changes(rows, k, True)
            out[k] = dict(changes=c, seconds=round(s, 1), per_min=per_minute(c, s), still_changes=cs,
                          still_seconds=round(ss, 1), still_per_min=per_minute(cs, ss))
        return out


class SpatialTracker:
    def __init__(self, room, cfg=None, bands=None):
        cfg = cfg or {}
        self.room = room
        self.measure = dict(MEASURE, **cfg.get("measure", {}))
        self.track_cfg = dict(TRACK, **cfg.get("track", {}))
        self.modes = {k: dict(v, **cfg.get("modes", {}).get(k, {})) for k, v in MODES.items()}
        self.activity_cfg = dict(ACTIVITY, **cfg.get("activity", {}))
        self.space = dict(SPACE, **cfg.get("space", {}))
        self.bands = {r: [tuple(b) for b in v] for r, v in (bands or {}).items()}
        self.trackers = {r: RangeTracker(self.track_cfg, self.measure) for r in RADARS}
        self.last = {r: None for r in RADARS}
        self.frame_t = {r: None for r in RADARS}
        self.mode, self.moving_until = "SETTLING", None
        self.shown = self.pending = self.pending_since = None
        self.revision = None
        self.debug = {r: deque(maxlen=400) for r in RADARS}

    def geometry(self):
        if self.revision != self.room.revision:
            self.revision = self.room.revision
            r = self.room
            self.view = {}
            for sid, s in r.room["sensors"].items():
                dx, dy = r.x-s["x_m"], r.y-s["y_m"]
                bearing = (np.degrees(np.arctan2(dy, dx))-s["heading_deg"]+180) % 360-180
                # Includes gate 0 (under 0.75 m), which the datasheet envelope leaves out: live near-field returns
                # with someone present need somewhere to go other than an arbitrary far cell.
                self.view[sid] = (r.range[sid] <= S.RANGE_M[1]) & (np.abs(bearing) <= S.FOV_DEG)
            self.prior = np.where(r.inside, 1., self.space["outside_prior"])
            self.shown = self.pending = None

    def set_bands(self, bands):
        self.bands = {r: [tuple(b) for b in v] for r, v in (bands or {}).items()}

    def activity(self, end, label, state, points, mask=()):
        a = self.activity_cfg
        fast = []
        for r in RADARS:
            if r in mask:
                continue
            w = [p["values"] for p in points.get(r, []) if p.get("values") and end-a["fast_window_s"]*NS < p["host_ns"] <= end]
            if len(w) >= 5:
                me = float(np.mean([v.get("moving_energy") or 0 for v in w]))
                fr = float(np.mean([target_bits(v) & 1 for v in w]))
                fast.append(me >= a["fast_energy"] and fr >= a["fast_fraction"])
        cue = bool(fast) and all(fast)
        moving = state in ("ENTERING", "EXITING") or label == "WALKING" or cue
        if moving:
            self.moving_until = end+int(a["settle_s"]*NS)
            mode = "MOVING"
        elif self.moving_until is not None and end <= self.moving_until:
            mode = "SETTLING"
        elif label == "STATIONARY":
            mode = "STILL"
        else:
            mode = "SETTLING"
        self.mode = mode
        return dict(mode=mode, fast_cue=cue, phase8_label=label, tracker_state=state)

    def feed(self, points, end, mask=()):
        for r in RADARS:
            if r in mask:
                continue
            tr, last = self.trackers[r], self.last[r]
            for p in points.get(r, []):
                t = p["host_ns"]
                if t > end or (last is not None and t <= last):
                    continue
                v = p.get("values")
                tr.update(t, v, self.mode, self.bands.get(r, ()), self.modes)
                self.last[r] = last = t
                if v:
                    self.frame_t[r] = t
                    o, s = tr.track, target_bits(v)
                    self.debug[r].append((t, v.get("stationary_distance_cm") if s & 2 else None,
                                          v.get("moving_distance_cm") if s & 1 else None,
                                          v.get("detection_distance_cm"), None if o is None else round(o.mu, 3),
                                          None if o is None else round(math.sqrt(o.var), 3), tr.rival(t)))

    def update(self, end, points, label=None, state=None, mask=(), radars=None, active=True):
        """Advance to end_ns and return the stabilized estimate, or None.

        radars: radar -> dict(engaged, clear) from the phase 9 tracker. Like the phase 9 estimate, only a radar that
        holds a person places them; a radar that reports nothing at all (clear) lowers the probability inside its
        coverage; anything in between adds no evidence. Without radars every fresh radar counts as engaged."""
        self.geometry()
        act = self.activity(end, label, state, points, mask)
        self.feed(points, end, mask)
        fresh = {r: r not in mask and self.frame_t[r] is not None and end-self.frame_t[r] <= self.activity_cfg["fresh_s"]*NS
                 for r in RADARS}
        role = {}
        for r in RADARS:
            d = (radars or {}).get(r) if radars is not None else dict(engaged=True)
            role[r] = None if not fresh[r] or not d else "engaged" if d.get("engaged") else \
                "clear" if d.get("clear") else None
        outs = {r: self.trackers[r].output(end, self.modes[self.mode]) if role[r] == "engaged" else None
                for r in RADARS}
        if not active:
            self.shown = self.pending = self.pending_since = None
            return None
        if not any(outs.values()):
            # Kept across short gaps so a radar that blinks out does not make the zone start over.
            return None
        return self.estimate(end, outs, role, act)

    def estimate(self, end, outs, role, act):
        sp, room = self.space, self.room
        post, rings = self.prior.copy(), []
        for r in RADARS:
            o = outs[r]
            if role[r] == "clear":
                post *= 1-sp["clear_weight"]*self.view[r]
                continue
            if o is None:
                continue
            ring = np.zeros_like(post)
            for c in o["components"]:
                s = math.hypot(c["sigma_m"], sp["range_res_m"])
                ring += c["weight"]*np.exp(-.5*((room.range[r]-c["range_m"])/s)**2)
            ring *= self.view[r]
            rings.append(ring)
            post *= sp["eps"]+(1-sp["eps"])*ring
        consistent = True
        if len(rings) == 2 and float((rings[0]*rings[1]).max()) < sp["inconsistent"]:
            consistent = False
        total = post.sum()
        if total <= 0:
            return None
        post = post/total
        inside = room.inside
        outside = float(post[~inside].sum())
        probs = {}
        for k, name in enumerate(room.names):
            m = float(post[inside & (room.zone == k)].sum())
            if m >= .005:
                probs[name] = round(m, 3)
        flat = post.ravel()
        order = np.argsort(flat)[::-1]
        n = int(np.searchsorted(np.cumsum(flat[order]), sp["credible"]))+1
        credible = np.zeros(flat.shape, bool)
        credible[order[:n]] = True
        credible = credible.reshape(post.shape)
        cx, cy = float((post*room.x).sum()), float((post*room.y).sum())
        spread = math.sqrt(max(0., float((post*((room.x-cx)**2+(room.y-cy)**2)).sum())))
        argmax = zone_label(probs, outside, sp)
        cand = zone_label(probs, outside, sp, self.shown)
        dwell = self.modes[act["mode"]]["dwell_s"]
        # Dwell counts from when the shown zone stopped being plausible, not from when one particular rival
        # appeared, so evidence that wanders between two rivals still moves the label once it has left the zone.
        if self.shown is None:
            self.shown, self.pending, self.pending_since = cand, None, None
        elif cand != self.shown:
            if self.pending_since is None:
                self.pending_since = end
            self.pending = cand
            if end-self.pending_since >= dwell*NS:
                self.shown, self.pending, self.pending_since = cand, None, None
        else:
            self.pending = self.pending_since = None
        peak = float(post.max())
        cm = S.CELL_M
        cells = [[round(float(room.x[j, i]-cm/2), 2), round(float(room.y[j, i]-cm/2), 2), round(float(post[j, i]/peak), 3),
                  bool(credible[j, i])]
                 for j, i in zip(*np.nonzero(post >= sp["cell_floor"]*peak))]
        near = [r for r, o in outs.items() if o and o["range_m"] < self.measure["near_m"]]
        text = label_text(self.shown)
        if near:
            text += " · very close to "+" and ".join("radar 1" if r == "radar1" else "radar 2" for r in near)
        if not consistent:
            text += " · the two radar ranges do not meet, so the region is broad"
        radars = {}
        for r in RADARS:
            o = outs[r]
            radars[r] = {k: o[k] for k in ("status", "range_m", "sigma_m", "dominant_m", "support", "unsupported_s",
                                           "candidates", "switches")} if o else \
                dict(status="NO_RANGE" if role[r] == "engaged" else (role[r] or "UNUSED").upper())
            radars[r]["components"] = [{k: round(v, 3) for k, v in c.items()} for c in o["components"]] if o else []
        held = 0. if self.pending_since is None else round((end-self.pending_since)/NS, 1)
        return dict(zone=list(self.shown), label=text, pending=None if self.pending is None else list(self.pending),
                    pending_s=held,
                    argmax_zone=list(argmax), probabilities=probs, outside_fraction=round(outside, 3),
                    centroid_m=[round(cx, 2), round(cy, 2)], spread_m=round(spread, 2),
                    credible_area_m2=round(float(credible.sum()*cm*cm), 2), credible_level=sp["credible"],
                    consistent=consistent, mode=act["mode"], activity=act, dwell_s=dwell, radars=radars, cells=cells,
                    status="ESTIMATED",
                    caveat="Range-only estimate on an ILLUSTRATIVE layout from filtered radar ranges; a coarse region "
                           "with its uncertainty, not a precise location and not a person count")

    def debug_series(self, now, span_s=30.):
        out = {}
        for r in RADARS:
            rows = [x for x in self.debug[r] if x[0] >= now-span_s*NS]
            out[r] = dict(t=[round((x[0]-now)/NS, 2) for x in rows],
                          stationary=[None if x[1] is None else x[1]/100 for x in rows],
                          moving=[None if x[2] is None else x[2]/100 for x in rows],
                          detection=[None if x[3] is None else x[3]/100 for x in rows],
                          filtered=[x[4] for x in rows], sigma=[x[5] for x in rows], rival=[x[6] for x in rows])
        return out
