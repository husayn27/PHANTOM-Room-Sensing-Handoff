"""Independent CSI inference, modality comparison and read-only signal diagnostics.

CSI inference accepts only CSI points and its existing trained expert. No radar or
context input is accepted. Confidence is model output, not calibrated accuracy.
"""
from collections import deque
import math
import time

import numpy as np

import phantom_adaptive as A

MODES = ("wifi", "radar", "combined")


def prediction(p, basis, latency_ms=0., reason=None):
    if p is None:
        return dict(label="UNKNOWN", occupancy="UNKNOWN", probabilities=None,
                    p_occupied=None, confidence=None, occupancy_confidence=None,
                    entropy=None, uncertain=True, basis=basis, reason=reason,
                    compute_ms=latency_ms)
    p = np.asarray(p, dtype=float)
    o = float(1-p[0])
    # Binary occupancy is not the argmax of three classes: splitting occupied
    # probability across stationary/walking must not turn a person into EMPTY.
    label = "EMPTY" if o < .5 else A.CLASSES[1+int(np.argmax(p[1:]))]
    return dict(label=label, occupancy="OCCUPIED" if o >= .5 else "VACANT",
                probabilities=dict(zip(A.CLASSES, map(float, p))), p_occupied=o,
                confidence=float(p.max()), occupancy_confidence=max(o, 1-o),
                entropy=float(-np.sum(p*np.log(np.maximum(p, 1e-12)))/math.log(3)),
                uncertain=max(o, 1-o) < .65, basis=basis, reason=reason,
                compute_ms=latency_ms)


def wifi_only(points, end_ns, model, variant="dynamic"):
    """Frozen existing CSI Random Forest; no calibration, fitting or other sensors."""
    began = time.perf_counter()
    f, info = A.csi_features(A.clean(points, end_ns), end_ns, variant)
    p = None if f is None else model.predict_proba(f[None, :])[0]
    out = prediction(p, "Existing CSI-only Random Forest", (time.perf_counter()-began)*1000,
                     None if f is not None else "Insufficient fresh CSI packets")
    out.update(info=info, sensors=["csi1"], validation="EXPLORATORY; cross-room accuracy unmeasured")
    return out


def radar_only(points, end_ns, engine, mask=()):
    began = time.perf_counter()
    experts = {}
    for sid in A.RADARS:
        f, info = A.radar_features(A.clean(points.get(sid, []), end_ns), end_ns)
        p = None if f is None or sid in mask else engine.models[sid].predict_proba(f[None, :])[0]
        experts[sid] = dict(p=p, info=info)
    evidence = dict(experts=experts, context={})
    p, basis = A.fuse(evidence, "any_radar", engine.cfg)
    out = prediction(p, basis, (time.perf_counter()-began)*1000)
    out["sensors"] = [sid for sid, e in experts.items() if e["p"] is not None]
    return out


def route_prediction(pred, out, mode):
    """Adapts a single-modality prediction into the decision dict the downstream
    pipeline (tracker, anomaly monitor, guide, supervisor, automation, history)
    consumes, so an inference-mode selection genuinely re-routes decisions.

    The combined engine's own decision is preserved under combined_* keys.
    Routed modes get empty context flags: neither Wi-Fi-only nor radar-only
    inference may use the accelerometer or light sensor, so automation must not
    see a LIGHTS_OFF flag borrowed from the combined engine. Reliability is
    reported LOW for the experimental Wi-Fi path so downstream consumers stay
    conservative; radar keeps the combined engine's reliability assessment.
    A None/UNKNOWN prediction routes as UNKNOWN, never as an empty room.
    """
    if mode not in MODES or mode == "combined":
        return out
    routed = dict(out)
    routed.update(
        occupancy=pred["occupancy"],
        label=pred["label"],
        probabilities=pred.get("probabilities"),
        p_occupied=pred.get("p_occupied"),
        confidence=pred.get("confidence"),
        occupancy_confidence=pred.get("occupancy_confidence"),
        reliability="LOW" if mode == "wifi" else out.get("reliability"),
        mode=mode,
        context=dict(flags=[]),
        routed_from=mode,
        combined_occupancy=out.get("occupancy"),
        combined_label=out.get("label"),
        routing_note=(f"Decision routed to the {mode}-only pipeline; the combined "
                      "engine's decision is preserved under combined_* keys. "
                      "Confidence is an uncalibrated model score."),
    )
    return routed


class Transitions:
    """Debounced inferred occupancy transitions; never measured doorway crossings."""
    def __init__(self):
        self.stable = self.pending = None
        self.since = None
        self.events = deque(maxlen=12)
        self.last_ns = None

    def update(self, pred, now_ns):
        if self.last_ns is not None and (now_ns <= self.last_ns or now_ns-self.last_ns > 2_000_000_000):
            self.stable = self.pending = self.since = None
        self.last_ns = now_ns
        value = pred["occupancy"]
        if value == "UNKNOWN" or pred["uncertain"]:
            self.pending = self.since = self.stable = None
        elif value != self.pending:
            self.pending, self.since = value, now_ns
        elif now_ns-self.since >= 2_000_000_000 and self.stable != value:
            if self.stable is not None:
                self.events.appendleft(dict(t_ns=now_ns, kind="INFERRED_ENTRY" if value == "OCCUPIED" else "INFERRED_EXIT"))
            self.stable = value
        return dict(state=self.stable or "UNKNOWN", events=list(self.events),
                    basis="Two-second stable occupancy transitions, not measured entry/exit crossings")


class EmptyReference:
    """Operator-initiated lightweight CSI reference; never retrains the classifier."""
    def __init__(self, now_ns):
        self.start_ns = now_ns+15_000_000_000
        self.stop_ns = self.start_ns+10_000_000_000
        self.state, self.reason, self.reference = "COUNTDOWN", None, None

    def update(self, points, now_ns):
        if self.state in ("COMPLETE", "FAILED"):
            return
        self.state = "COUNTDOWN" if now_ns < self.start_ns else "RECORDING"
        if now_ns < self.stop_ns:
            return
        pts = [p for p in points if self.start_ns <= p['host_ns'] <= self.stop_ns and p['values'] is not None]
        gaps = [b['host_ns']-a['host_ns'] for a,b in zip(pts,pts[1:])]
        if (len(pts)<35 or pts[-1]['host_ns']-pts[0]['host_ns']<8_500_000_000 or
                max(gaps, default=0)>1_000_000_000 or len({p.get('epoch') for p in pts})!=1):
            self.state, self.reason = "FAILED", "Incomplete or interrupted CSI reference; previous reference preserved"
            return
        a=np.array([p['values']['spectrum'] for p in pts])
        db=20*np.log10(np.maximum(a,1.))
        shape=db-np.median(db,axis=1,keepdims=True)
        center=np.median(shape,axis=0)
        noise=np.sqrt(np.mean((shape-center)**2,axis=1))
        self.reference=dict(kind="OPERATOR_CONFIRMED_EMPTY",shape_db=center.tolist(),
                            change_threshold_db=float(max(1.,np.quantile(noise,.99)*1.5)),
                            start_ns=self.start_ns,stop_ns=self.stop_ns,packets=len(pts),
                            affects="Channel-change diagnostic only; frozen CSI model unchanged")
        self.state="COMPLETE"

    def summary(self, now_ns):
        return dict(state=self.state,reason=self.reason,
                    remaining_s=max(0.,(self.stop_ns-now_ns)/1e9),
                    instruction="Leave the room during the 15-second countdown; stay out for 10-second recording")


def diagnostics(points, end_ns, reference=None):
    """Amplitude processing on contiguous packets; raw complex values stay in journals.

    Spectra use interpolation only on a gap-bounded, single-epoch time segment.
    Frequencies are descriptive signal frequencies, never a breathing estimate.
    """
    began = time.perf_counter()
    pts = [p for p in points if end_ns-30_000_000_000 < p["host_ns"] <= end_ns and p["values"] is not None]
    if not pts or end_ns-pts[-1]["host_ns"] > 1_000_000_000:
        return dict(available=False, reason="CSI unavailable or stale", compute_ms=0.)
    start = 0
    for i in range(1, len(pts)):
        if (pts[i]["host_ns"]-pts[i-1]["host_ns"] > 1_000_000_000 or
                pts[i].get("epoch") != pts[i-1].get("epoch") or
                pts[i].get("sequence", i) <= pts[i-1].get("sequence", i-1)):
            start = i
    pts = pts[start:]
    times = np.array([p["host_ns"] for p in pts], dtype=float)/1e9
    a = np.array([p["values"]["spectrum"] for p in pts], dtype=float)
    db = 20*np.log10(np.maximum(a, 1.))
    shape = db-np.median(db, axis=1, keepdims=True)
    dt = np.diff(times)
    hz = float(1/np.median(dt)) if len(dt) and np.median(dt)>0 else None
    gaps = sum(max(0, b.get("sequence", 0)-x.get("sequence", 0)-1) for x, b in zip(pts, pts[1:]))
    filtered = np.array([np.median(shape[max(0,i-2):i+1], axis=0) for i in range(len(shape))])
    std = shape.std(axis=0)
    active = std > 1e-6
    corr = np.eye(a.shape[1])
    if len(a) > 2 and active.sum() > 1:
        corr[np.ix_(active, active)] = np.corrcoef(shape[:, active].T)
    signal = shape[:, int(np.argmax(std))]
    spectrogram, freqs, spec_t = [], [], []
    pca = []
    if len(a) >= 20 and hz and hz > 0:
        grid = np.arange(times[0], times[-1]+.1/hz, 1/hz)
        uniform = np.column_stack([np.interp(grid, times, shape[:, j]) for j in range(a.shape[1])])
        centered = uniform-uniform.mean(0)
        cov = centered.T@centered/max(1, len(centered)-1)
        eig, vec = np.linalg.eigh(cov)
        principal = centered@vec[:, -1]
        pca = principal.tolist()
        width = min(len(grid), max(16, int(round(hz*4))))
        freqs = np.fft.rfftfreq(width, 1/hz).tolist()
        for i in range(0, len(grid)-width+1, max(1, width//4)):
            x = principal[i:i+width]
            power = np.abs(np.fft.rfft((x-x.mean())*np.hanning(width)))**2
            spectrogram.append((10*np.log10(np.maximum(power, 1e-12))).tolist())
            spec_t.append(float(grid[i+width//2]-times[-1]))
    change = None
    if reference and len(reference.get("shape_db", [])) == a.shape[1]:
        change = float(np.sqrt(np.mean((np.median(shape[-min(20,len(shape)):], axis=0)-reference["shape_db"])**2)))
    # Sanitized phase from raw payloads (I/Q stays in journals; decode on demand).
    # Wrapped to [-pi, pi] for display; unwrapped series never leaves the process.
    phase = dict(available=False, reason="No decodable raw CSI payloads in window",
                 wrapped=None, coherence_1s=None, packets=0)
    iq_rows = []
    try:
        from phantom_csi20 import iq_from_line, sanitize_phase_iq
        for p in pts:
            raw = p.get("raw_hex")
            if not raw:
                continue
            try:
                iq_rows.append(iq_from_line(bytes.fromhex(raw)))
            except Exception:
                continue
    except Exception:
        iq_rows = []
    ph = None
    if len(iq_rows) >= 20:
        iq = np.asarray(iq_rows, dtype=np.complex128)
        ph = sanitize_phase_iq(iq)  # [T, 56] unwrapped, carrier-referenced
        lag = max(1, int(round(hz))) if hz else 20
        steps = ph[lag:] - ph[:-lag]
        coherence = float(np.abs(np.mean(np.exp(1j*steps)))) if steps.size else None
        phase = dict(available=True, reason=None, coherence_1s=coherence,
                     packets=len(iq_rows),
                     wrapped=np.round(np.angle(np.exp(1j*ph)), 3).tolist(),
                     basis="Carrier-referenced sanitized phase; EXPERIMENTAL display, not a presence signal")
    # Candidate periodic-component analysis on the same 30 s window (E7 groundwork).
    periodic = dict(status="unavailable", reasons=["analysis not run"], elapsed_ms=None)
    if hz and hz >= 1 and len(a) >= int(20*hz):
        try:
            import phantom_periodic
            aligned = ph if ph is not None and len(ph) == len(a) else None
            v = phantom_periodic.analyze_window(times-times[0], a, aligned, hz)
            periodic = dict(status=v.get("status"), reasons=list(v.get("reasons", [])),
                            elapsed_ms=round(float(v.get("elapsed_ms", 0.)), 2))
            if v.get("freq_hz") is not None:
                periodic.update(freq_hz=float(v["freq_hz"]), confidence=float(v["confidence"]),
                                agreement=float(v["agreement"]), channel=v.get("channel"),
                                autocorr_strength=None if v.get("autocorr_strength") is None
                                else float(v["autocorr_strength"]),
                                motion_ratio=float(v.get("motion_ratio", 0.)))
        except Exception as exc:
            periodic = dict(status="unavailable", reasons=[f"analysis error: {exc}"],
                            elapsed_ms=None)
    periodic["label"] = ("Candidate periodic component (research detection, "
                         "never a breathing measurement)" if periodic["status"] == "candidate"
                         else "No validated periodic candidate")
    out = dict(available=True, packet_count=len(pts), rate_hz=hz,
               observed_hz=None if len(times)<2 or times[-1]<=times[0] else float((len(times)-1)/(times[-1]-times[0])),
               timestamp_interval_ms=None if not len(dt) else dict(median=float(np.median(dt)*1000), p95=float(np.quantile(dt,.95)*1000), std=float(dt.std()*1000)),
               sequence_gaps=int(gaps), sequence_gap_fraction=gaps/max(1,gaps+len(pts)),
               loss_basis="Observed transmitter counter gaps; not independently measured over-air loss",
               times_s=(times-times[-1]).tolist(), raw_amplitude=a.tolist(), filtered_shape_db=filtered.tolist(),
               variance=(std**2).tolist(), correlation=np.nan_to_num(corr).tolist(),
               motion_index=None if len(a)<2 else float(np.mean(np.abs(np.diff(shape,axis=0)))),
               raw_signal=a[:,int(np.argmax(std))].tolist(), filtered_signal=filtered[:,int(np.argmax(std))].tolist(),
               pca_signal=pca, spectrogram_db=spectrogram, frequencies_hz=freqs, spectrogram_times_s=spec_t,
               environmental_change_db=change, reference_kind=None if not reference else reference.get("kind"),
               latest_shape_db=shape[-1].tolist(), phase=phase, periodic=periodic,
               neural_activations=None, neural_status="Existing live CSI expert is a Random Forest; no CSI neural model deployed",
               compute_ms=(time.perf_counter()-began)*1000)
    return out
