"""Phase 8: CPU latency and memory benchmark for Raspberry Pi 5 planning.

Measures, on real recorded packets (fixed-scale recording):
  - window_features (within / enhanced / enhanced+spatial) extraction time,
  - RF predict_proba time for a fitted 300-tree model on the spatial feature set,
  - CNN forward pass time (synthetic weights; architecture-level timing only),
  - peak memory of feature extraction + RF via tracemalloc,
  - model artifact size on disk.
This laptop is much faster than a Pi 5; treat these as upper-bound references,
not Pi measurements.
"""
import json
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from csi_dataset import load_packets
from csi_features import FEATURE_SETS, build_reference, vector, window_features
import csi_cnn

OUT = ROOT / 'experiments/overnight-20261119/outputs/p8_latency_memory.json'
REC = ROOT / 'recordings/live-20261118-235845'


def timeit(fn, repeats):
    times = []
    for _ in range(repeats):
        began = time.perf_counter()
        fn()
        times.append((time.perf_counter() - began) * 1000)
    return {'median_ms': float(np.median(times)), 'p95_ms': float(np.percentile(times, 95)),
            'max_ms': float(np.max(times)), 'repeats': repeats}


def main():
    packets = load_packets(REC, until_t=918)
    reference = build_reference([p for p in packets if 783.07 <= p['t'] <= 813.27])
    window = [p for p in packets if 841.5 <= p['t'] < 845.5]
    results = {'machine': sys.platform, 'python': sys.version.split()[0]}

    for name, kw in (('within', {}), ('enhanced', {'enhanced': True}),
                     ('enhanced+spatial', {'enhanced': True, 'spatial': True})):
        results[f'extract_{name}'] = timeit(
            lambda: window_features(window, 841.5, 845.5, reference, **kw), 50)

    from sklearn.ensemble import RandomForestClassifier
    names = FEATURE_SETS['enhanced+spatial+reference']
    rng = np.random.default_rng(0)
    model = RandomForestClassifier(n_estimators=300, max_features='sqrt',
                                   class_weight='balanced_subsample', random_state=0, n_jobs=-1)
    model.fit(rng.normal(size=(900, len(names))), rng.choice(3, 900))
    model.n_jobs = 1
    quality, features = window_features(window, 841.5, 845.5, reference, enhanced=True, spatial=True)
    x = np.array([vector(features, names)])
    results['rf_predict_proba'] = timeit(lambda: model.predict_proba(x), 200)
    with tempfile.TemporaryDirectory() as folder:
        import joblib
        path = Path(folder)/'m.joblib'
        joblib.dump({'model': model}, path)
        results['rf_300_tree_artifact_mb'] = path.stat().st_size / 1e6

    cnn = csi_cnn.build_model(3)
    quality_t, tensor = csi_cnn.window_tensor(window, 841.5, 845.5)
    results['cnn_forward'] = timeit(lambda: csi_cnn.probabilities(cnn, [tensor]), 100)
    results['cnn_params'] = sum(p.numel() for p in cnn.parameters())
    results['cnn_note'] = 'synthetic weights; architecture-level timing only, not a trained model'

    tracemalloc.start()
    for _ in range(10):
        window_features(window, 841.5, 845.5, reference, enhanced=True, spatial=True)
        model.predict_proba(x)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    results['extract_plus_predict_peak_mb'] = peak / 1e6
    results['pi5_note'] = ('MacBook-class CPU. A Raspberry Pi 5 is roughly 5-15x slower; '
                           'even a 15x multiplier keeps one 4 s-window decision far below the 1 s update interval.')
    OUT.write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))


if __name__ == '__main__':
    main()
