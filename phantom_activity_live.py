"""P2/P4: real-time activity intelligence engine (live + replay + sim-live).

Consumes the SAME points the studio already buffers (radar1, radar2, csi1),
decodes CSI with the CRC-verified decoder from the offline pipeline, builds a
causal 4 s window ending at the current decide tick, and runs the packaged
ActivityModel. Feature extraction is byte-identical to the evaluated offline
pipeline (phantom_activity_model.ActivityModel.csi_features).

Also implements Free Movement mode: sustained-novelty event recording with
pre/post context, dedup, bounded storage, and the five display statuses
(KNOWN / UNCERTAIN / POSSIBLE_NOVEL / ENV_SHIFT / UNAVAILABLE).

Physical validation is PENDING: tonight's integration is exercised through
recorded streams (sim-live/replay). No replay data is substituted for live
physical measurements in any metric claim.
"""
import base64
import binascii
import collections
import json
import os
import threading
import time
import zlib

import numpy as np

import csi_metrics
from phantom_activity_model import ActivityModel
from phantom_rep_study_classroom import trial_grid

CARRIERS = csi_metrics.CARRIERS
FS = 20.0
WIN_S = 4.0
# 12 packets/4 s = 3 Hz floor. The 20 Hz classroom stream is the reference, but
# trial_grid interpolates gaps < 0.5 s and the overnight rate study showed 5 Hz
# retains ~95% of 20 Hz accuracy, so sparser streams are accepted (the health
# card always shows the measured rate). Below ~3 Hz the window is genuinely
# undersampled and the engine reports UNAVAILABLE.
MIN_PACKETS = 12
MIN_COVERAGE = 0.7
NOVEL_SUSTAIN_TICKS = 3
POST_CONTEXT_S = 10.0
PRE_CONTEXT_S = 10.0
COOLDOWN_S = 10.0
HISTORY = 150
MAX_EVENTS = 200
MAX_EVENT_BYTES = 500_000_000
# A persistently novel stream must not grow one event forever: cap rows
# (300 x 35 KB ~ 10 MB) and finalize so a new event can start after cooldown.
MAX_EVENT_ROWS = 300

STATUS = ("KNOWN", "UNCERTAIN", "POSSIBLE_NOVEL", "ENV_SHIFT", "UNAVAILABLE")


def decode_csi(raw_hex):
    """CSI_B64: identical to phantom_classroom_dataset._decode_csi_z (CRC-verified).
    Legacy CSI_DATA rows (older bedroom recordings, no CRC) decode through the
    same carrier selection math; they are unverified by construction and are
    counted separately via decode_csi_format for honest health reporting."""
    try:
        text = bytes.fromhex(raw_hex).decode("ascii")
        fields = text.strip().split(",")
        if fields[0] == "CSI_B64":
            if len(fields) != 16:
                return None, False
            payload = base64.b64decode(fields[15], validate=True)
            if len(payload) != int(fields[12]):
                return None, False
            head = text[:text.rindex(",", 0, text.rindex(",")) + 1].encode()
            if zlib.crc32(payload, zlib.crc32(head)) != int(fields[14], 16):
                return None, False
            b = [v - 256 if v > 127 else v for v in payload]
        elif fields[0] == "CSI_DATA":
            import csv
            row = next(csv.reader([text.strip()]))
            payload = json.loads(row[-1])
            if len(payload) != 256 or any(type(v) is not int or not -128 <= v <= 127
                                          for v in payload):
                return None, False
            b = payload
        else:
            return None, False
        z = np.array([complex(b[2 * (64 + k % 64)], b[2 * (64 + k % 64) + 1])
                      for k in CARRIERS], dtype=np.complex64)
        return z, True
    except (ValueError, binascii.Error, IndexError, json.JSONDecodeError, StopIteration):
        return None, False


def decode_csi_format(raw_hex):
    """'b64' (CRC-verified), 'legacy' (no CRC), or 'unknown'."""
    if raw_hex.startswith("4353495f423634"):  # CSI_B64
        return "b64"
    if raw_hex.startswith("4353495f44415441"):  # CSI_DATA
        return "legacy"
    return "unknown"


def radar_vec(values):
    v = values or {}
    return [(v.get("detection_distance_cm") or 0) / 100.0,
            float(v.get("moving_energy") or 0), float(v.get("stationary_energy") or 0),
            float(bool(v.get("moving_target"))), float(bool(v.get("stationary_target"))),
            float(bool(v.get("reported_presence")))]


class EventRecorder:
    """Bounded on-disk store for unknown events. Survives restarts."""

    def __init__(self, folder):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)
        self.lock = threading.Lock()

    def list(self):
        out = []
        for fn in sorted(os.listdir(self.folder)):
            if fn.endswith(".json"):
                try:
                    with open(os.path.join(self.folder, fn)) as fh:
                        meta = json.load(fh)
                    out.append(meta)
                except (OSError, ValueError):
                    continue
        out.sort(key=lambda m: m.get("created_utc", ""), reverse=True)
        return out

    def _total_bytes(self):
        total = 0
        for fn in os.listdir(self.folder):
            try:
                total += os.path.getsize(os.path.join(self.folder, fn))
            except OSError:
                pass
        return total

    def _enforce_bounds(self):
        metas = [m for m in self.list() if m.get("status") != "open"]
        metas.sort(key=lambda m: m.get("created_utc", ""))
        while len(metas) > MAX_EVENTS or self._total_bytes() > MAX_EVENT_BYTES:
            victim = metas.pop(0)
            for suffix in (".json", ".npz"):
                try:
                    os.remove(os.path.join(self.folder, victim["event_id"] + suffix))
                except OSError:
                    pass
            if not metas:
                break

    def save(self, event_id, meta, arrays=None):
        with self.lock:
            tmp = os.path.join(self.folder, event_id + ".json.tmp")
            with open(tmp, "w") as fh:
                json.dump(meta, fh, indent=1)
            os.replace(tmp, os.path.join(self.folder, event_id + ".json"))
            if arrays:
                ntmp = os.path.join(self.folder, event_id + ".npz.tmp")
                with open(ntmp, "wb") as fh:
                    np.savez_compressed(fh, **arrays)
                os.replace(ntmp, os.path.join(self.folder, event_id + ".npz"))
            self._enforce_bounds()

    def load_arrays(self, event_id):
        path = os.path.join(self.folder, event_id + ".npz")
        return np.load(path) if os.path.exists(path) else None

    def update_meta(self, event_id, **fields):
        path = os.path.join(self.folder, event_id + ".json")
        with self.lock:
            if not os.path.exists(path):
                return None
            with open(path) as fh:
                meta = json.load(fh)
            meta.update(fields)
            tmp = path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(meta, fh, indent=1)
            os.replace(tmp, path)
            return meta


class ActivityEngine:
    """Tick-driven; fed from window_points each decide cycle."""

    def __init__(self, model: ActivityModel, events_dir, get_clock=None):
        self.model = model
        self.recorder = EventRecorder(events_dir)
        self.lock = threading.Lock()
        self.get_clock = get_clock or time.monotonic_ns
        self.free_movement = False
        self.history = collections.deque(maxlen=HISTORY)
        self.raw_ring = collections.deque(maxlen=int((WIN_S + PRE_CONTEXT_S + 2) * FS) * 2)
        self.last = None            # last prediction dict
        self.status = "UNAVAILABLE"
        self.status_since = None
        self.novel_run = 0
        self.open_event = None
        self.cooldown_until = 0.0
        self.csi_crc_fail = 0
        self.csi_decoded = 0
        self.csi_legacy = 0  # legacy CSI_DATA rows carry no CRC; counted separately
        self.ticks = 0
        self.infer_ms_ema = None

    # ------------------------------------------------------------- tick
    def tick(self, end_ns, pts):
        """end_ns: current data-time (monotonic). pts: window_points(end, span)."""
        t_start = time.perf_counter()
        lo = end_ns - int(WIN_S * 1e9)
        csi_pts = [p for p in pts.get("csi1", []) if lo <= p["host_ns"] <= end_ns]
        ts, zs = [], []
        for p in csi_pts:
            z, ok = decode_csi(p.get("raw_hex", ""))
            self.csi_decoded += 1
            if decode_csi_format(p.get("raw_hex", "")) == "legacy":
                self.csi_legacy += 1
            if ok:
                ts.append(p["host_ns"]); zs.append(z)
            else:
                self.csi_crc_fail += 1
        r1_pts = [p for p in pts.get("radar1", []) if lo <= p["host_ns"] <= end_ns]
        r2_pts = [p for p in pts.get("radar2", []) if lo <= p["host_ns"] <= end_ns]
        r1 = [radar_vec(p.get("values")) for p in r1_pts]
        r2 = [radar_vec(p.get("values")) for p in r2_pts]
        r1_t = [p["host_ns"] for p in r1_pts]
        r2_t = [p["host_ns"] for p in r2_pts]
        # aux: pair accel xyz with light adc by host_ns (same peripheral packet)
        light_by_t = {p["host_ns"]: (p.get("values") or {}).get("adc_raw")
                      for p in pts.get("light1", []) if lo <= p["host_ns"] <= end_ns}
        aux_rows = []
        for p in pts.get("accelerometer1", []):
            if not (lo <= p["host_ns"] <= end_ns):
                continue
            a = (p.get("values") or {}).get("xyz_m_s2") or [0, 0, 0]
            aux_rows.append([a[0], a[1], a[2], float(light_by_t.get(p["host_ns"]) or 0)])
        # raw ring for event pre/post context (keep short tuples to bound RAM)
        for t, z in zip(ts, zs):
            self.raw_ring.append((t, z))
        now = time.monotonic()

        with self.lock:
            self.ticks += 1
            if len(ts) < MIN_PACKETS:
                self._set_status("UNAVAILABLE")
                self._close_event_if_any(now, reason="data_unavailable")
                self._push_history(end_ns, None)
                return
            _g, gz, mask = trial_grid(np.stack(zs), np.array(ts, dtype=np.int64))
            coverage = float(mask.mean()) if mask is not None and len(mask) else 0.0
            if gz is None or len(gz) < int(WIN_S * FS * MIN_COVERAGE) or coverage < MIN_COVERAGE:
                self._set_status("UNAVAILABLE")
                self._close_event_if_any(now, reason="data_unavailable")
                self._push_history(end_ns, None)
                return

            pred = self.model.predict(gz, r1, r2, r1_t, r2_t, aux_rows)
            fused = pred["views"].get("fused", {})
            csi_v = pred["views"].get("csi", {})
            radar_v = pred["views"].get("radar", {})
            novel = pred["novelty"]["novel"]
            self.novel_run = self.novel_run + 1 if novel else 0
            occ = fused.get("occ", {}).get("pred")
            occ_conf = (fused.get("occ", {}).get("conf") or 0.0)
            cls3_conf = (fused.get("cls3", {}).get("conf") or 0.0)

            # signal-quality: csi rate inside the window vs 20 Hz nominal
            span = max(1e-9, (ts[-1] - ts[0]) / 1e9)
            csi_rate = len(ts) / span
            radar_fresh = bool(r1) and bool(r2)
            env_shift = bool(novel and (csi_rate < FS * 0.6 or not radar_fresh))

            if env_shift:
                status = "ENV_SHIFT"
            elif self.novel_run >= NOVEL_SUSTAIN_TICKS:
                status = "POSSIBLE_NOVEL"
            elif not novel and occ_conf >= 0.6 and (cls3_conf >= 0.5 or occ == "EMPTY"):
                status = "KNOWN"
            else:
                status = "UNCERTAIN"
            self._set_status(status)

            intensity = min(1.0, (np.mean([r[1] for r in r1 + r2]) / 50.0)) if (r1 or r2) else 0.0
            entry = dict(t_ns=int(end_ns), status=status,
                         occ=occ, occ_conf=round(occ_conf, 3),
                         count=fused.get("count", {}).get("pred"),
                         cls3=fused.get("cls3", {}).get("pred"),
                         cls3_conf=round(cls3_conf, 3),
                         movement=fused.get("movement", {}).get("pred"),
                         moving=(fused.get("movement", {}).get("pred") not in (None, "stationary")),
                         intensity=round(float(intensity), 3),
                         novelty=pred["novelty"], closest_known=pred["closest_known"],
                         views={k: {h: v[h]["pred"] for h in v} for k, v in
                                dict(csi=csi_v, radar=radar_v, fused=fused).items()},
                         latency_ms=pred["latency"]["total_ms"],
                         health=dict(csi_rate=round(csi_rate, 1),
                                     csi_packets=len(ts), crc_fail=self.csi_crc_fail,
                                     radar1=len(r1) > 0, radar2=len(r2) > 0))
            self.last = entry
            self._push_history(end_ns, entry)
            ms = (time.perf_counter() - t_start) * 1e3
            self.infer_ms_ema = ms if self.infer_ms_ema is None else 0.9 * self.infer_ms_ema + 0.1 * ms
            self._recorder_step(now, end_ns, entry, gz, r1, r2)

    # ------------------------------------------------------------- recorder
    def _recorder_step(self, now, end_ns, entry, gz, r1, r2):
        if not self.free_movement:
            return
        novel_sustained = entry["novelty"]["novel"] and self.novel_run >= NOVEL_SUSTAIN_TICKS
        if self.open_event is None:
            if novel_sustained and now >= self.cooldown_until:
                pre = [(t, z) for t, z in self.raw_ring
                       if t >= end_ns - int((WIN_S + PRE_CONTEXT_S) * 1e9)]
                self.open_event = dict(
                    event_id=time.strftime("evt-%Y%m%dT%H%M%SZ", time.gmtime()) + f"-{int(end_ns % 1e9):09d}",
                    started_monotonic=now, start_ns=int(end_ns), last_novel_ns=int(end_ns),
                    pre=list(pre), rows=[], scores=[], nearest=entry["closest_known"],
                    first=entry)
        else:
            ev = self.open_event
            ev["rows"].append((int(end_ns), gz.astype(np.complex64)))
            ev["scores"].append(dict(t_ns=int(end_ns), novelty=entry["novelty"]["score"],
                                     status=entry["status"], closest=entry["closest_known"]["cls3"]))
            if entry["novelty"]["novel"]:
                ev["last_novel_ns"] = int(end_ns)
            quiet = (end_ns - ev["last_novel_ns"]) / 1e9
            if quiet >= POST_CONTEXT_S or len(ev["rows"]) >= MAX_EVENT_ROWS:
                if len(ev["rows"]) >= MAX_EVENT_ROWS:
                    ev["truncated"] = True
                self._finalize_event(ev)
                self.cooldown_until = now + COOLDOWN_S

    def _close_event_if_any(self, now, reason):
        if self.open_event is not None:
            ev = self.open_event
            ev["abort_reason"] = reason
            self._finalize_event(ev)
            self.cooldown_until = now + COOLDOWN_S

    def _finalize_event(self, ev):
        self.open_event = None
        if len(ev["rows"]) < 2:
            return  # too short to be useful; not an event
        # Window grids vary +-2 rows (78-80) with span jitter; pad short grids
        # with NaN (honest, maskable downstream) so the stack is rectangular.
        target = int(WIN_S * FS)
        rows_z = []
        for _t, g in ev["rows"]:
            if len(g) >= target:
                rows_z.append(g[:target])
            else:
                pad = np.full((target - len(g), g.shape[1]), np.nan, dtype=np.complex64)
                rows_z.append(np.concatenate([g, pad]))
        z = np.stack(rows_z)
        ts = np.array([r[0] for r in ev["rows"]], dtype=np.int64)
        pre_t = np.array([t for t, _z in ev["pre"]], dtype=np.int64) if ev["pre"] else np.array([], dtype=np.int64)
        pre_z = np.stack([_z for _t, _z in ev["pre"]]) if ev["pre"] else np.zeros((0, 56), np.complex64)
        meta = dict(schema="phantom-unknown-event-v1", event_id=ev["event_id"],
                    created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    status="unlabeled", label=None, group=None,
                    start_ns=ev["start_ns"], end_ns=int(ts[-1]),
                    duration_s=round((ts[-1] - ev["start_ns"]) / 1e9, 2),
                    n_windows=len(ts), pre_windows=len(pre_t),
                    grid_rows=int(WIN_S * FS), grid_pad="nan",
                    first_status=ev["first"]["status"],
                    nearest_known=ev["nearest"],
                    scores=ev["scores"],
                    abort_reason=ev.get("abort_reason"),
                    truncated=bool(ev.get("truncated")),
                    note="user-assigned labels only; predictions are never ground truth")
        self.recorder.save(ev["event_id"], meta,
                           arrays=dict(z=z, ts=ts, pre_z=pre_z, pre_t=pre_t))

    # ------------------------------------------------------------- helpers
    def _set_status(self, status):
        if status != self.status:
            self.status = status
            self.status_since = time.monotonic()

    def _push_history(self, end_ns, entry):
        if entry is None:
            self.history.append(dict(t_ns=int(end_ns), status="UNAVAILABLE"))
        else:
            self.history.append({k: entry[k] for k in
                                 ("t_ns", "status", "occ", "count", "cls3", "movement",
                                  "novelty", "latency_ms")})

    # ------------------------------------------------------------- state
    def state(self):
        with self.lock:
            return dict(available=True, status=self.status,
                        free_movement=self.free_movement,
                        last=self.last, history=list(self.history),
                        ticks=self.ticks, infer_ms_ema=(round(self.infer_ms_ema, 2)
                                                        if self.infer_ms_ema else None),
                        crc_fail=self.csi_crc_fail, decoded=self.csi_decoded,
                        legacy_rows=self.csi_legacy,
                        open_event=(self.open_event and self.open_event["event_id"]),
                        events_dir=self.recorder.folder)

    # ------------------------------------------------------------- actions
    def set_free_movement(self, enabled):
        with self.lock:
            self.free_movement = bool(enabled)
            if not enabled and self.open_event is not None:
                self._close_event_if_any(time.monotonic(), reason="free_movement_disabled")
        return self.state()

    def label_event(self, event_id, label, group=None):
        label = (label or "").strip()
        if not label:
            raise ValueError("label must be non-empty")
        return self.recorder.update_meta(event_id, label=label, status="labeled",
                                         group=group, labeled_utc=time.strftime(
                                             "%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

    def group_event(self, event_id, group):
        return self.recorder.update_meta(event_id, group=group)
