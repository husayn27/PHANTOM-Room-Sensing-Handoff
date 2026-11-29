"""Isolated-process CPU timings and peak RSS. Synthetic weights, never deployment."""
import io
import json
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def child(kind):
    import numpy as np
    from csi_dataset import load_packets
    from csi_features import build_reference, window_features, vector, FEATURE_SETS
    pk = load_packets(ROOT/'recordings/live-20261118-235845', until_t=918)
    ref = build_reference([p for p in pk if 783.07 <= p['t'] <= 813.27])
    points = [p for p in pk if 841.5 <= p['t'] < 845.5]
    if kind == 'rf':
        from sklearn.ensemble import RandomForestClassifier
        import joblib
        names = FEATURE_SETS['enhanced+spatial+reference']
        rng = np.random.default_rng(0)
        model = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=1,
                                       class_weight='balanced_subsample')
        model.fit(rng.normal(size=(900, len(names))), rng.choice(3, 900))
        def run():
            q, f = window_features(points, 841.5, 845.5, ref, enhanced=True, spatial=True)
            assert q['valid']
            return model.predict_proba(np.array([vector(f, names)]))
        buffer = io.BytesIO()
        joblib.dump(model, buffer)
        size = buffer.tell()
    else:
        import csi_cnn
        model = csi_cnn.build_model(3)
        def run():
            q, tensor = csi_cnn.window_tensor(points, 841.5, 845.5)
            assert q['valid']
            return csi_cnn.probabilities(model, [tensor])
        buffer = io.BytesIO()
        csi_cnn._torch().save(model.state_dict(), buffer)
        size = buffer.tell()
    for _ in range(10):
        run()
    times = []
    for _ in range(100):
        start = time.perf_counter()
        run()
        times.append((time.perf_counter() - start)*1000)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {'median_pipeline_ms': float(np.median(times)), 'p95_pipeline_ms': float(np.percentile(times, 95)),
            'serialized_model_bytes': size, 'peak_process_rss_mb': rss/(1e6 if sys.platform == 'darwin' else 1e3),
            'rss_scope': 'Process lifetime high-water mark including imports, input decoding and synthetic fitting.',
            'weights': 'synthetic; architecture timing only'}


if __name__ == '__main__':
    if len(sys.argv) == 2:
        print(json.dumps(child(sys.argv[1])))
    else:
        result = {'platform': platform.platform(), 'python': platform.python_version(),
                  'pi': 'Not measured; no multiplier or latency guarantee.'}
        for kind in ('rf', 'cnn'):
            proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), kind],
                                  capture_output=True, text=True, check=True)
            result[kind] = json.loads(proc.stdout)
        (Path(__file__).with_name('outputs')/'q9_resources.json').write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result, indent=2))
