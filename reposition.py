#!/usr/bin/env python3
"""phantom-hardware NEW-G: fault tolerance - reposition/drift alarm.

Per-link background profiles (mean win_l2-normalized amplitude during
declared-empty periods) are stable when nodes and room are static. A node
reposition, a moved large object, or a degraded link shifts the profile.
This watcher raises an alarm when cosine distance between the current
background estimate and the reference exceeds a threshold for a sustained
number of consecutive checks - "re-measure node_xy / inspect the link",
NOT "retrain" (see docs/SPATIAL_INTELLIGENCE.md governance).

Fault-tolerance split:
- link dropout augmentation: multilink_models.apply_link_dropout (implemented)
- silent slots / orphans / dups: phantom_multilink.PacketMatcher (implemented)
- per-link health scores: LinkHealth + quality_score (implemented)
- reposition alarm: this module
"""
import time
from dataclasses import dataclass, field

import numpy as np

from multilink_dsp import win_l2

SCHEMA = "phantom-reposition-v1"


@dataclass
class LinkDriftState:
    ema: np.ndarray = None
    n_updates: int = 0
    consecutive_bad: int = 0
    last_alarm_ns: int = -1  # -1 = never alarmed (first alarm has no cooldown)


class RepositionWatcher:
    """threshold: cosine distance above which a check counts as drifted
    (MEASURE during Phase-10; 0.05 is a placeholder prior, flagged).
    sustain: consecutive drifted checks before alarming.
    ema_alpha: background EMA rate per update.
    cooldown_s: minimum seconds between repeated alarms per link."""

    def __init__(self, reference_profiles, threshold=0.05, sustain=5,
                 ema_alpha=0.1, cooldown_s=300.0, measure_flag=True):
        self.ref = {l: np.asarray(v, dtype=np.float64)
                    for l, v in reference_profiles.items()}
        self.threshold = float(threshold)
        self.sustain = int(sustain)
        self.ema_alpha = float(ema_alpha)
        self.cooldown_ns = int(cooldown_s * 1e9)
        self.measure_flag = measure_flag
        self.state = {l: LinkDriftState() for l in self.ref}

    def update(self, link, amp_window, now_ns=None):
        """amp_window: (n_t, n_c) raw amplitudes from a DECLARED-EMPTY period.
        Returns dict(status, drift, alarmed). Unknown links are ignored."""
        if link not in self.ref:
            return None
        now_ns = int(time.time_ns()) if now_ns is None else int(now_ns)
        st = self.state[link]
        profile = win_l2(np.asarray(amp_window, dtype=np.float64)).mean(axis=0)
        st.ema = profile if st.ema is None else \
            (1 - self.ema_alpha) * st.ema + self.ema_alpha * profile
        st.n_updates += 1
        a, b = st.ema, self.ref[link]
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        drift = 1.0 - float(a @ b / denom) if denom > 0 else 1.0
        drifted = drift > self.threshold
        st.consecutive_bad = st.consecutive_bad + 1 if drifted else 0
        alarmed = False
        if st.consecutive_bad >= self.sustain and (
                st.last_alarm_ns < 0
                or now_ns - st.last_alarm_ns > self.cooldown_ns):
            alarmed = True
            st.last_alarm_ns = now_ns
        return {"link": link, "drift": round(drift, 4), "drifted": drifted,
                "consecutive_bad": st.consecutive_bad, "alarmed": alarmed,
                "measure_flag": self.measure_flag}

    def status(self):
        return {l: {"n_updates": s.n_updates,
                    "consecutive_bad": s.consecutive_bad,
                    "alarmed": s.last_alarm_ns >= 0}
                for l, s in self.state.items()}


def reference_from_empty(windows):
    """Build a reference profile from empty-room windows: mean of per-window
    mean win_l2 profiles. windows: iterable of (n_t, n_c) arrays."""
    profs = [win_l2(np.asarray(w, dtype=np.float64)).mean(axis=0)
             for w in windows]
    return np.mean(np.stack(profs), axis=0)
