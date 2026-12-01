"""P7/P8: novelty archive + clustering + continual-learning workflow.

Harvests the replay engine's UNKNOWN-flagged windows (novelty gate, LOF, 5%
train FPR) that fall OUTSIDE labeled trials - the between-trial life of the
room (transitions, setup, re-positioning, the degraded-link outage) - and
clusters them in the fused feature space. The archive is the raw material
for the next labeling round: instead of collecting trials blind, the
conductor samples cluster representatives.

Continual workflow (the deliverable is the procedure):
  1. replay new acquisition through the frozen engine -> novel windows
  2. cluster; label 1-3 representative windows per cluster (cheap)
  3. extend trials.jsonl -> re-run phantom_classroom_dataset.py (manifest v2)
  4. refit heads; grouped CV must not regress > 2 points on old tasks
     (non-regression gate vs the archived heads-report.json)
  5. if pass: promote; else keep old model and quarantine new labels
"""
import argparse
import base64
import binascii
import collections
import json
import os
import pickle
import time
import zlib

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import csi_metrics
from phantom_rep_study_classroom import REPS, trial_grid

CARRIERS = csi_metrics.CARRIERS
REPS_USED = ("common_mode", "pca", "norm_amp")
FS = 20.0
WIN_S = 4.0


def decode_csi(raw_hex):
    try:
        text = bytes.fromhex(raw_hex).decode("ascii")
        fields = text.strip().split(",")
        if fields[0] != "CSI_B64" or len(fields) != 16:
            return None
        payload = base64.b64decode(fields[15], validate=True)
        if len(payload) != int(fields[12]):
            return None
        head = text[:text.rindex(",", 0, text.rindex(",")) + 1].encode()
        if zlib.crc32(payload, zlib.crc32(head)) != int(fields[14], 16):
            return None
        b = [v - 256 if v > 127 else v for v in payload]
        return np.array([complex(b[2 * (64 + k % 64)], b[2 * (64 + k % 64) + 1])
                         for k in CARRIERS], dtype=np.complex64)
    except (ValueError, binascii.Error, IndexError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--decisions", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--acq", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kmax", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    bundle = pickle.load(open(args.model, "rb"))
    decisions = [json.loads(l) for l in open(args.decisions)]
    novel = [d for d in decisions if d["novelty"]["novel"] and not d["truth"]]
    print(f"{len(novel)} novel unlabeled decisions of {len(decisions)}")

    # full CSI stream (journal clock)
    ts, zs = [], []
    with open(os.path.join(args.acq, "radar2", "events.jsonl")) as fh:
        for line in fh:
            if '"csi_packet"' not in line:
                continue
            r = json.loads(line)
            if r.get("kind") != "csi_packet":
                continue
            z = decode_csi(r["payload"].get("raw_hex", ""))
            if z is not None:
                ts.append(r["payload"]["host_ns"])
                zs.append(z)
    ts = np.array(ts, dtype=np.int64)
    print(f"csi stream: {len(ts)} packets")

    feats, kept = [], []
    for d in novel:
        t = d["t_ns"]
        lo, hi = np.searchsorted(ts, [t - WIN_S * 1e9, t])
        if hi - lo < 24:
            continue
        _g, gz, mask = trial_grid(np.stack(zs[lo:hi]), ts[lo:hi])
        if gz is None or len(gz) < int(WIN_S * FS * 0.7):
            continue
        csi = np.concatenate([REPS[n](gz, bundle["ctx"]) for n in REPS_USED])
        feats.append(np.concatenate([csi, np.zeros(26, dtype=np.float32)]))
        kept.append(d)
    if not feats:
        raise SystemExit("no novel windows could be featurized")
    # NOTE: radar features are zeroed here (the archive cares about CSI-side
    # novelty structure); the scaler was fit on csi+radar so zeros = mean-ish
    # radar. Documented limitation; clustering is driven by CSI structure.
    X = bundle["scaler"].transform(np.stack(feats))
    print(f"featurized {len(X)} novel windows")

    best = None
    for k in range(2, args.kmax + 1):
        km = KMeans(n_clusters=k, n_init=8, random_state=42).fit(X)
        sil = silhouette_score(X, km.labels_, sample_size=min(1500, len(X)),
                               random_state=42)
        print(f"k={k} silhouette={sil:.4f}")
        if best is None or sil > best[1]:
            best = (k, sil, km)
    k, sil, km = best
    labels = km.labels_

    archive_path = os.path.join(args.out, "novelty-archive.jsonl")
    with open(archive_path, "w") as fh:
        for d, c in zip(kept, labels):
            fh.write(json.dumps(dict(t_ns=d["t_ns"], t_rel_s=d["t_rel_s"],
                                     novelty=d["novelty"]["score"], cluster=int(c),
                                     pred=d["pred"])) + "\n")

    clusters = collections.defaultdict(list)
    for d, c in zip(kept, labels):
        clusters[int(c)].append(d["t_rel_s"])
    summary = dict(schema="phantom-novelty-archive-v1",
                   generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   n_novel_decisions=len(novel), n_featurized=len(X),
                   k=k, silhouette=round(float(sil), 4),
                   clusters=[dict(cluster=c, n=len(v),
                                  t_min=round(min(v), 1), t_max=round(max(v), 1),
                                  span_s=round(max(v) - min(v), 1))
                             for c, v in sorted(clusters.items())],
                   workflow=["replay new acquisition through frozen engine",
                             "cluster novel windows; label cluster representatives",
                             "extend trials; re-run dataset extractor (manifest v2)",
                             "refit; grouped CV non-regression gate (<2pt drop)",
                             "promote or quarantine"],
                   elapsed_s=round(time.time() - t0, 1))
    with open(os.path.join(args.out, "novelty-clusters.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary["clusters"], indent=1))
    print(f"wrote {archive_path} + novelty-clusters.json in {summary['elapsed_s']}s")


if __name__ == "__main__":
    main()
