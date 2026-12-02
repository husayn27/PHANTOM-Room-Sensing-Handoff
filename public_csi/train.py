"""Reproducible raw-CSI transfer experiment. Run with Python 3.11+ and NumPy."""
import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from html import escape
import numpy as np

LABELS = ["empty", "static", "moving"]
# Symmetric interior bins, away from DC, invalid first word and edge guards.
BINS = np.r_[6:26, 38:58]
ROOT = Path(__file__).resolve().parents[1]


def windows(times, amps, *, centered=False):
    """Four-second nonoverlapping windows pooled into 20 Hz time bins."""
    t, a = np.asarray(times), np.asarray(amps)
    if len(t) < 2:
        return []
    if np.any(np.diff(t) < 0) or not np.isfinite(a).all():
        raise ValueError("Nonmonotonic time or nonfinite amplitudes")
    result = []
    # Scheduled ESP32 frames arrive with jitter around each 50 ms tick.
    origin = t[0] - (0.025 if centered else 0.0)
    for start in np.arange(origin, t[-1] - 3.95, 4):
        lo, hi = np.searchsorted(t, [start, start + 4])
        ids = np.floor((t[lo:hi] - start) * 20).astype(int).clip(0, 79)
        bins, counts = np.unique(ids, return_counts=True)
        if len(bins) < 64 or max(np.diff(np.r_[-1, bins, 80])) > 5:
            continue
        sums = np.zeros((80, a.shape[1]))
        np.add.at(sums, ids, a[lo:hi])
        signal = 20 * np.log10(np.maximum(sums[bins] / counts[:, None], 1))
        level = np.median(signal, axis=1)
        shape = signal - level[:, None]
        steps = np.diff(shape, axis=0)[np.diff(bins) == 1]
        feat = []
        for v in (shape.std(axis=0), np.mean(np.abs(steps), axis=0),
                  np.ptp(shape, axis=0), np.median(shape, axis=0)):
            feat.extend(np.quantile(v, [.1, .25, .5, .75, .9]))
        feat.extend([np.std(level), np.ptp(level), np.mean(abs(np.diff(level)))])
        result.append(feat)
    return result


def read_trial(archive, name, buet, bins=BINS):
    times, amps = [], []
    with archive.open(name) as f:
        for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
            if buet:
                if r["sig_mode"] != "1" or r["csi_len"] != "256":
                    continue
                raw, sep, length = r["csi_data"], ",", 256
                timestamp = float(r["pc_elapsed_s"])
            else:
                if r["role"] != "AP" or r["sig_mode"] != "1" or r["len"] != "384":
                    continue
                # The logger exports the first 128 LLTF bytes of a 384-byte frame.
                raw, sep, length = r["CSI_DATA"], " ", 128
                timestamp = int(r["local_timestamp"]) / 1e6
            iq = np.fromstring(raw.strip().strip("[]"), sep=sep, dtype=float)
            if len(iq) != length or np.max(abs(iq)) > 128:
                continue
            amps.append(np.hypot(iq[2*bins], iq[2*bins+1]))
            times.append(timestamp)
    return windows(times, amps)


def load_zip(path, buet):
    rows = []
    with zipfile.ZipFile(path) as z:
        if buet:
            manifest, = [n for n in z.namelist() if n.endswith('/phase2/data/manifest.csv')]
            prefix = manifest.split('/phase2/')[0] + '/'
            with z.open(manifest) as f:
                trials = [(r['session_id'], r['label'], r['split'], prefix+r['rx1_csv'])
                          for r in csv.DictReader(io.TextIOWrapper(f))]
        else:
            trials = []
            for name in sorted(z.namelist()):
                m = re.search(r'/01-tvat-raw/(tvat-([A-Z]+)-([1-6]))\.csv$', name)
                if m:
                    trials.append((m[1], m[2], 'train' if int(m[3]) <= 3 else 'val', name))
        for trial, label, split, name in trials:
            x = read_trial(z, name, buet)
            print(trial, split, len(x), "usable windows", flush=True)
            if not x:
                print("Excluded: insufficient contiguous packets", flush=True)
            rows.extend((trial, label, split, features) for features in x)
    return rows


def fit(rows, classes, start=None):
    data = [r for r in rows if r[2] == 'train']
    x = np.array([r[3] for r in data])
    y = np.array([classes.index(r[1]) for r in data])
    if not data or not classes or set(y) != set(range(len(classes))):
        raise ValueError("Insufficient training coverage")
    rng = np.random.default_rng(4764)
    mu, sd = x.mean(0), np.maximum(x.std(0), .05)
    x = np.clip((x-mu)/sd, -8, 8)
    w = rng.normal(0, .13, (x.shape[1], 24))
    b = np.zeros(24)
    if start is not None:
        w, b = start["w"].copy(), start["b"].copy()
    v = rng.normal(0, .13, (24, len(classes)))
    c = np.zeros(len(classes))
    # Class-balanced full-batch cross-entropy with a fixed schedule.
    weights = 1 / np.bincount(y)[y]
    weights /= weights.sum()
    for epoch in range(250):
        h = np.tanh(x @ w + b)
        scores = h @ v + c
        p = np.exp(scores - scores.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        if epoch % 50 == 0:
            print(f"epoch {epoch:3d}  loss {-np.dot(weights, np.log(p[np.arange(len(y)), y])):.3f}", flush=True)
        p[np.arange(len(y)), y] -= 1
        grad = p * weights[:, None]
        dh = (grad @ v.T) * (1-h*h)
        v -= .08 * (h.T @ grad + .001*v)
        c -= .08 * grad.sum(0)
        w -= .08 * (x.T @ dh + .001*w)
        b -= .08 * dh.sum(0)
    return dict(mu=mu, sd=sd, w=w, b=b, v=v, c=c, classes=np.array(classes))


def evaluate(model, rows, split):
    labels = model["classes"].tolist()
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    records = []
    for trial, label, group, features in rows:
        if split != group:
            continue
        x = np.clip((features-model["mu"])/model["sd"], -8, 8)
        pred = int(np.argmax(np.tanh(x @ model["w"] + model["b"]) @ model["v"] + model["c"]))
        cm[labels.index(label), pred] += 1
        records.append((trial, label, labels[pred]))
    support = cm.sum(1)
    return dict(classes=labels, confusion=cm.tolist(), windows=len(records),
                trials=len(set(r[0] for r in records)),
                balanced_accuracy=float((cm.diagonal()[support>0]/support[support>0]).mean()),
                accuracy=float(np.trace(cm)/cm.sum()), predictions=records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--buet', type=Path, required=True)
    p.add_argument('--thu4n', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    results = {}
    source = load_zip(args.thu4n, False)
    labels = sorted({r[1] for r in source})
    pre = fit(source, labels)
    np.savez(args.out/'source.npz', **pre)
    results['Source activity codes, later repetitions'] = evaluate(pre, source, 'val')
    target = load_zip(args.buet, True)
    runs = [('BUET from scratch', None), ('BUET after public pretraining', pre)]
    for i, (name, initialization) in enumerate(runs):
        model = fit(target, LABELS, initialization)
        np.savez(args.out/f'buet-{i}.npz', **model)
        for split in ('val','test'):
            results[f'{name} / {split}'] = evaluate(model, target, split)
    (args.out/'metrics.json').write_text(json.dumps(results, indent=1))
    info = {}
    for path in (args.buet, args.thu4n):
        with path.open('rb') as f, zipfile.ZipFile(path) as z:
            info[path.name] = dict(sha256=hashlib.file_digest(f, 'sha256').hexdigest(), commit=z.comment.decode())
    (args.out/'inputs.json').write_text(json.dumps(info, indent=2))
    html = ['<!doctype html><meta charset=utf-8><title>PHANTOM · Public CSI</title>',
            '<style>body{max-width:840px;margin:4em auto;font:17px/1.5 system-ui;color:#17303b}h1{font-size:2.6em}table{border-collapse:collapse}td,th{padding:6px 16px;border:1px solid #bbb}</style>',
            '<h1>PHANTOM public CSI training</h1><p>Single receiver · 4-second windows · recorded ESP32 data. Rows give the observed class and columns give the prediction. BUET holds out participants. These results measure performance within each source environment.</p>']
    for name, r in results.items():
        print(name, r['balanced_accuracy'], r['windows'], flush=True)
        html += [f'<h2>{escape(name)}</h2><p>Balanced accuracy <b>{r["balanced_accuracy"]:.1%}</b> across {r["windows"]} windows from {r["trials"]} trials.</p><table><tr><th>Observed</th>']
        html += [f'<th>{escape(s)}</th>' for s in r['classes']]
        html += ['</tr>']
        for s, counts in zip(r['classes'], r['confusion']):
            html += ['<tr><th>'+escape(s)+'</th>'+''.join(f'<td>{n}</td>' for n in counts)+'</tr>']
        html += ['</table>']
    (args.out/'results.html').write_text(''.join(html))


if __name__ == '__main__':
    main()
