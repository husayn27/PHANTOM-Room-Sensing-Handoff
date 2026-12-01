#!/usr/bin/env python3
"""phantom-hardware NEW-C: multi-link DSP pipeline.

Extends the single-link feature stack (experiments/finegrained-20261201) to the
four-ESP32 link sets defined in docs/PHANTOM_MULTILINK_ARCHITECTURE.md:

- per-link normalization: win_l2 (per-packet L2 over the carrier vector) -
  the ONLY normalization that survived the Ph13 de-biased evaluation; it
  removes per-link gain (path loss, AGC) while preserving multipath shape,
  which is exactly what makes links comparable before cross-link statistics.
- per-link windowing on uniform grids (NEW-B LinkGrid, Ph2 mask conventions).
- cross-link alignment by grid time (packet-level alignment is already
  sequence-keyed in PacketMatcher; windows span many packets so grid-time
  grouping with an explicit tolerance is the correct level here).
- CrossLinkAssembler: fixed-dimension vector from a variable, possibly
  incomplete link set - quality-weighted mean/std/max/min over present links,
  presence mask, quality vector, dominant-link one-hot. This is the interface
  every NEW-D head consumes: constant dimension regardless of which links
  are alive, with mask+quality dims so heads can down-weight degraded frames.

Physics notes:
- wmean = spatial consensus (motion visible across most links),
  wstd  = spatial selectivity (response localized to few links),
  wmax/wmin = extremes; dominant-link one-hot tells the head WHICH pair sees
  the gesture strongest (position/geometry information without phase coherence:
  amplitude only, per NEW-A - cross-device phase coherence is not assumed).
"""
from dataclasses import dataclass, field

import numpy as np

from phantom_multilink import LinkGrid, quality_score

SCHEMA = "phantom-multilink-dsp-v1"


# ---------------------------------------------------------------- per-link
def win_l2(amp):
    """Per-timestep L2 normalization of the carrier vector (Ph13-supported).
    amp: (n_t, n_c) magnitudes -> each row has unit norm (zero rows stay zero).
    Exactly invariant to per-packet gain: win_l2(g_t * a_t) == win_l2(a_t)."""
    a = np.asarray(amp, dtype=np.float64)
    n = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.where(n > 0, n, 1.0)


def link_windows(records, grid: LinkGrid, n_samples, hop, min_cover=0.9):
    """records: LinkRecords of ONE link (any clock, will be sorted).
    -> (windows (m, n_samples, n_c), starts_ns (m,), cover (m,))
    Windows are sliced on the uniform grid; coverage = mean grid mask."""
    recs = sorted(records, key=lambda r: r.tx_seq)
    t = np.array([r.host_ns for r in recs], dtype=np.int64)
    amp = np.stack([np.asarray(r.amp, dtype=np.float64) for r in recs])
    gt, gv, mask = grid.build(t, amp)
    if gt is None:
        return (np.zeros((0, n_samples, amp.shape[1])), np.zeros(0, np.int64),
                np.zeros(0))
    ws, starts, cover = [], [], []
    for s in range(0, len(gv) - n_samples + 1, hop):
        c = float(mask[s:s + n_samples].mean())
        if c < min_cover:
            continue
        ws.append(gv[s:s + n_samples])
        starts.append(gt[s])
        cover.append(c)
    if not ws:
        return (np.zeros((0, n_samples, amp.shape[1])), np.zeros(0, np.int64),
                np.zeros(0))
    return np.stack(ws), np.asarray(starts, dtype=np.int64), np.asarray(cover)


# ---------------------------------------------------------------- alignment
@dataclass
class AlignedWindow:
    """One cross-link time slice: the window from each link covering t0,
    or None where the link has no window within tolerance."""
    t0_ns: int
    windows: dict = field(default_factory=dict)   # link_id -> (amp_win, cover)


def align_windows(windows_by_link, tol_ns):
    """windows_by_link: {link_id: (windows, starts_ns, cover)}.
    Greedy earliest-start grouping across links; a window joins the group if
    its start is within tol_ns of the group anchor. Each window used once.
    -> list[AlignedWindow] sorted by t0."""
    items = []
    for link, (ws, starts, cover) in windows_by_link.items():
        for i in range(len(starts)):
            items.append((int(starts[i]), link, i))
    items.sort()
    used = [False] * len(items)
    groups = []
    for i, (t0, link, wi) in enumerate(items):
        if used[i]:
            continue
        grp = AlignedWindow(t0_ns=t0)
        for j in range(i, len(items)):
            tj, lj, wj = items[j]
            if used[j] or lj in grp.windows:
                continue
            if abs(tj - t0) <= tol_ns:
                ws, starts, cover = windows_by_link[lj]
                grp.windows[lj] = (ws[wj], float(cover[wj]))
                used[j] = True
        used[i] = True
        groups.append(grp)
    return groups


# ---------------------------------------------------------------- assembly
class CrossLinkAssembler:
    """Variable link set -> fixed vector. link_order fixes both the expected
    links and the column layout; output dimension is 4*D + 3*L regardless of
    which links are present (absent links contribute zeros; the mask and
    quality dims carry the information about WHO is absent)."""

    STATS = ("wmean", "wstd", "wmax", "wmin")

    def __init__(self, link_order, feat_dim):
        self.link_order = list(link_order)
        self.L = len(self.link_order)
        self.D = int(feat_dim)
        self.index = {l: i for i, l in enumerate(self.link_order)}
        self.dim = 4 * self.D + 3 * self.L

    def assemble(self, per_link_feat, quality=None):
        """per_link_feat: {link_id: (D,) feature vector} - may be any subset.
        quality: {link_id: 0..1} (default 1.0 for present links).
        -> (dim,) float64; deterministic given inputs."""
        vecs, wts = [], []
        for l, v in per_link_feat.items():
            v = np.asarray(v, dtype=np.float64).ravel()
            if v.shape[0] != self.D:
                raise ValueError(f"link {l}: expected dim {self.D}, got {v.shape[0]}")
            q = 1.0 if quality is None else float(quality.get(l, 0.0))
            vecs.append((l, v, max(0.0, q)))
        out = np.zeros(self.dim)
        mask = np.zeros(self.L)
        qvec = np.zeros(self.L)
        if vecs:
            W = np.array([q for _, _, q in vecs])
            V = np.stack([v for _, v, _ in vecs])
            if W.sum() > 0:
                w = W / W.sum()
            else:
                w = np.full(len(vecs), 1.0 / len(vecs))
            stats = {
                "wmean": (w[:, None] * V).sum(axis=0),
                "wstd": np.sqrt((w[:, None] * (V - (w[:, None] * V).sum(axis=0)) ** 2).sum(axis=0)),
                "wmax": V.max(axis=0),
                "wmin": V.min(axis=0),
            }
            for i, name in enumerate(self.STATS):
                out[i * self.D:(i + 1) * self.D] = stats[name]
            # dominant link = largest feature energy among present links
            energy = [(l, float(np.linalg.norm(v))) for l, v, _ in vecs]
            dom = max(energy, key=lambda x: x[1])[0]
            for l, v, q in vecs:
                mask[self.index[l]] = 1.0
                qvec[self.index[l]] = q
            out[4 * self.D + self.L + self.index[dom]] = 1.0
        base = 4 * self.D
        out[base:base + self.L] = mask
        out[base + 2 * self.L:base + 3 * self.L] = qvec
        return out

    def describe(self):
        return {"schema": SCHEMA, "link_order": self.link_order,
                "feat_dim": self.D, "dim": self.dim,
                "layout": {"stats": [f"{n}[{self.D}]" for n in self.STATS],
                           "mask": f"mask[{self.L}]",
                           "dominant_onehot": f"dom[{self.L}]",
                           "quality": f"quality[{self.L}]"}}


# ---------------------------------------------------------------- quality
def qualities_from_health(health_report):
    """LinkHealth.report() -> {link_id: 0..1} via the declared score."""
    return {link: quality_score(h) for link, h in health_report.items()}
