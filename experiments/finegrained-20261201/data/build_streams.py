#!/usr/bin/env python3
"""Ph2: reconstruct the synchronized raw-signal dataset from the frozen
classroom extraction (dataset.npz). READ-ONLY on the originals.

Per trial (status==done, verdict in valid/questionable) we store:
  csi grid (20 Hz, uniform mono_ns): z complex64, amp, unwrapped phase,
    adjacent-carrier phase difference (same packet, single chain - the only
    phase reference this hardware supports), rssi, validity mask
  radar1/radar2 (native t + 6 dims, plus 10 Hz grid + mask)
  aux (native t + 4 dims, plus 10 Hz grid + mask)
Labels (sidecar json): occ/count/cls3/movement/activity (via
phantom_rep_study_classroom.trial_labels), two_person_activity,
multi-label activity list, n_moving/n_stationary (None for transient
trials), spatial_tag/distance/split/verdict/boundaries.

Single-chain note: phase_adj is the phase difference between adjacent
subcarriers measured by the SAME RF chain in the SAME packet - valid.
No cross-antenna phase exists on this hardware.

Usage: python3 build_streams.py [--dataset path] [--meta path] [--out path]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from phantom_rep_study_classroom import FS, trial_grid, trial_labels  # noqa: E402

DATASET = "experiments/overnight-20261201/dataset/dataset.npz"
META = "experiments/overnight-20261201/dataset/dataset-meta.json"
OUT = "experiments/finegrained-20261201/data/streams.npz"
LABELS_OUT = "experiments/finegrained-20261201/data/streams-labels.json"

FS10 = 10.0
TRANSIENT_SINGLE = {"entering", "exiting", "sit_to_stand", "stand_to_sit"}
TRANSIENT_TWO = {"both_entering", "both_exiting",
                 "one_enters_one_stationary", "one_exits_one_stationary"}
TWO_TO_LIST = {
    "both_sitting": ["sitting", "sitting"],
    "both_standing": ["standing", "standing"],
    "both_walking": ["walking", "walking"],
    "same_direction": ["walking", "walking"],
    "one_sitting_one_walking": ["sitting", "walking"],
    "one_standing_one_walking": ["standing", "walking"],
    "both_entering": ["entering", "entering"],
    "both_exiting": ["exiting", "exiting"],
    "one_enters_one_stationary": ["entering", "stationary_unspecified"],
    "one_exits_one_stationary": ["exiting", "stationary_unspecified"],
}
TWO_MOVING = {
    "both_sitting": (0, 2), "both_standing": (0, 2),
    "both_walking": (2, 0), "same_direction": (2, 0),
    "one_sitting_one_walking": (1, 1), "one_standing_one_walking": (1, 1),
}


def unwrap_phase(z):
    return np.unwrap(np.angle(z), axis=0).astype(np.float32)


def grid10(t, x):
    """Uniform 10 Hz grid over native rows; interp continuous cols,
    nearest for the trailing flag cols (>= 3rd-from-last). Returns grid,
    gx, mask (gaps > 0.7 s invalid)."""
    if len(t) < 4:
        return None, None, None
    span = (t[-1] - t[0]) / 1e9
    n = max(1, int(round(span * FS10)))
    grid = t[0] + np.arange(n) * (1e9 / FS10)
    x = np.asarray(x, dtype=np.float64)
    gx = np.empty((n, x.shape[1]), dtype=np.float32)
    for j in range(x.shape[1]):
        if j >= x.shape[1] - 3:  # boolean flags -> nearest neighbor
            idx = np.clip(np.searchsorted(t, grid), 0, len(t) - 1)
            left = np.clip(idx - 1, 0, len(t) - 1)
            take = np.where(np.abs(t[idx] - grid) < np.abs(t[left] - grid), idx, left)
            gx[:, j] = x[take, j]
        else:
            gx[:, j] = np.interp(grid, t, x[:, j])
    mask = np.ones(n, bool)
    gaps = np.where(np.diff(t) > 0.7e9)[0]
    for g in gaps:
        a = int((t[g] - t[0]) / 1e9 * FS10)
        b = int((t[g + 1] - t[0]) / 1e9 * FS10)
        mask[max(0, a - 1):min(n, b + 1)] = False
    return grid, gx, mask


def moving_stationary(t):
    """(n_moving, n_stationary); None entries for transient trials."""
    lab = trial_labels(t)
    tp = t.get("two_person_activity")
    if t["occupant_count"] == 0:
        return 0, 0
    if tp:
        if tp in TWO_MOVING:
            return TWO_MOVING[tp]
        return None, None
    acts = [a for a in (t.get("participants") or {}).values() if a]
    if len(acts) != 1:
        return None, None
    a = acts[0]
    if a in TRANSIENT_SINGLE:
        return None, None
    if a in ("walking", "fast_walking"):
        return 1, 0
    return 0, 1  # static postures + gestures: person present, not locomoting


def main():
    meta = json.load(open(META))
    ds = np.load(DATASET)
    trials = [t for t in meta["trials"] if t["status"] == "done"
              and t.get("verdict") in ("valid", "questionable")]
    trials.sort(key=lambda t: t["start_mono_ns"])

    out = {}
    labels = {"schema": "phantom-streams-labels-v1", "fs_csi": FS, "fs_grid10": FS10,
              "single_chain_phase_note": "phase_adj = same-packet adjacent-subcarrier "
                                         "phase difference (only valid reference)",
              "trials": {}}
    skipped = []
    for t in trials:
        tid = t["trial_id"]
        z, ct = ds[f"{tid}__csi_z"], ds[f"{tid}__csi_t"]
        grid, zg, mask = trial_grid(z.astype(np.complex128), ct.astype(np.float64))
        if grid is None:
            skipped.append((tid, "csi grid too short"))
            continue
        p = f"{tid}__"
        out[p + "csi_grid_t"] = grid.astype(np.int64)
        out[p + "csi_z"] = zg.astype(np.complex64)
        out[p + "csi_amp"] = np.abs(zg).astype(np.float32)
        ph = unwrap_phase(zg)
        out[p + "csi_phase_uw"] = ph
        out[p + "csi_phase_adj"] = np.diff(ph, axis=1).astype(np.float32)
        rssi = ds[f"{tid}__csi_rssi"].astype(np.float64)
        out[p + "csi_rssi"] = np.interp(grid, ct.astype(np.float64), rssi).astype(np.float32)
        out[p + "csi_mask"] = mask
        out[p + "csi_seq"] = ds[f"{tid}__csi_seq"]
        out[p + "csi_t_raw"] = ct
        for node in ("radar1", "radar2", "aux"):
            tt, xx = ds[f"{tid}__{node}_t"], ds[f"{tid}__{node}_x"]
            out[p + node + "_t"] = tt
            out[p + node + "_x"] = xx
            g, gx, m = grid10(tt.astype(np.float64), xx)
            if g is not None:
                out[p + node + "_grid_t"] = g.astype(np.int64)
                out[p + node + "_grid_x"] = gx
                out[p + node + "_grid_mask"] = m

        lab = trial_labels(t)
        tp = t.get("two_person_activity")
        nm, ns = moving_stationary(t)
        acts = [a for a in (t.get("participants") or {}).values() if a]
        labels["trials"][tid] = dict(
            split=t["split"], verdict=t.get("verdict"),
            occupant_count=t["occupant_count"],
            occ=lab["occ"], cls3=lab["cls3"], movement=lab["movement"],
            activity=lab["activity"], two_person_activity=tp,
            multi_label=([acts[0]] if len(acts) == 1 and not tp
                         else TWO_TO_LIST.get(tp, [])),
            n_moving=nm, n_stationary=ns,
            transient=(tp in TRANSIENT_TWO) or (len(acts) == 1 and acts[0] in TRANSIENT_SINGLE),
            spatial_tag=t.get("spatial_tag"), distance_m=t.get("distance_m"),
            start_mono_ns=t["start_mono_ns"], end_mono_ns=t["end_mono_ns"],
            grid_t0=int(grid[0]), grid_t1=int(grid[-1]),
        )

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, **out)
    with open(LABELS_OUT, "w") as fh:
        json.dump(labels, fh, indent=1)
    print(f"trials written: {len(labels['trials'])}; skipped: {skipped}")
    print(f"streams: {OUT} ({os.path.getsize(OUT)/1e6:.1f} MB)")
    print(f"labels:  {LABELS_OUT}")


if __name__ == "__main__":
    main()
