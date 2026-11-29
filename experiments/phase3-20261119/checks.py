"""Phase-3 reproducible offline checks. Outputs are exclusive-create, no deployment."""
import argparse
import io
import json
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def resource_check(kind):
    import numpy as np
    import joblib
    from csi_dataset import load_packets
    from csi_features import build_reference, window_features, vector, FEATURE_SETS
    from csi_temporal import CausalContext
    pk = load_packets(ROOT/'recordings/live-20261118-235845', until_t=918)
    ref = build_reference([p for p in pk if 783.07 <= p['t'] <= 813.27])
    points = [p for p in pk if 841.5 <= p['t'] < 845.5]
    if kind in ('rf', 'temporal_rf'):
        from sklearn.ensemble import RandomForestClassifier
        names = FEATURE_SETS['enhanced+spatial+reference']
        width = len(names)+(10 if kind == 'temporal_rf' else 0)
        rng = np.random.default_rng(0)
        model = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=1,
                                       class_weight='balanced_subsample')
        model.fit(rng.normal(size=(900, width)), rng.choice(3, 900))
        def run():
            q, f = window_features(points, 841.5, 845.5, ref, enhanced=True, spatial=True)
            assert q['valid']
            values = vector(f, names)
            if kind == 'temporal_rf':
                context = CausalContext()
                values += context.update(f, 845.5, ('fixture', 'fixture'))
            return model.predict_proba(np.asarray([values]))
        buffer = io.BytesIO()
        joblib.dump(model, buffer)
    else:
        import csi_cnn
        model = csi_cnn.build_model(3)
        def run():
            q, tensor = csi_cnn.window_tensor(points, 841.5, 845.5)
            assert q['valid']
            return csi_cnn.probabilities(model, [tensor])
        buffer = io.BytesIO()
        csi_cnn._torch().save(model.state_dict(), buffer)
    for _ in range(10):
        run()
    timings = []
    for _ in range(100):
        began = time.perf_counter()
        run()
        timings.append((time.perf_counter()-began)*1000)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {'median_pipeline_ms': float(np.median(timings)), 'p95_pipeline_ms': float(np.percentile(timings, 95)),
            'serialized_model_bytes': buffer.tell(), 'peak_process_rss_mb': rss/(1e6 if sys.platform == 'darwin' else 1e3),
            'scope': 'Synthetic architecture weights, real recorded input; not accuracy. Lifetime RSS includes imports/fit.',
            'checkpoint_saved': False}


def raw_parity():
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from csi_dataset import windows, load_sessions
    from csi_features import FEATURE_SETS, vector
    from csi_live_model import LiveClassifier
    from csi_replay import Replay, read_recording, offline_parity
    from csi_evaluation import digest
    rows = [r for r in windows(load_sessions(ROOT/'datasets/presence'), ['S01'], ROOT,
                               window_s=4., enhanced=True, spatial=True) if r['features']]
    names = FEATURE_SETS['enhanced+spatial+reference']
    model = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=1,
                                   class_weight='balanced_subsample')
    model.fit([vector(r['features'], names) for r in rows], [r['label'] for r in rows])
    bundle = {'model': model, 'classes': list(model.classes_), 'window_s': 4., 'uses_reference': True,
              'feature_names': names, 'enhanced': True, 'spatial': True}
    packets, events, provenance = read_recording(ROOT/'recordings/live-20261118-231101')
    runner = Replay(packets, events, provenance['receiver_id'], LiveClassifier(bundle))
    parity = offline_parity(runner, range(1, int(packets[-1]['t'])+5))
    assert parity['passed'], parity
    return {**parity, 'source_sha256': provenance['sha256'], 'training_session': 'original S01',
            'scope': 'In-memory research RF replay on its training source, parity only, NOT held-out accuracy.',
            'checkpoint_saved': False, 'deployed': False,
            'code_sha256': {name: digest(ROOT/name) for name in
                           ('csi_replay.py', 'csi_runtime.py', 'csi_features.py', 'csi_dataset.py')}}


def feature_parity():
    code = """
import hashlib, json
import numpy as np
from csi_dataset import load_sessions, windows
from csi_features import FEATURE_SETS, vector
from pathlib import Path
root = Path(%r)
rows = [r for r in windows(load_sessions(root/'datasets/presence'), ['S01'], root,
                          hop_s=1., window_s=4., enhanced=True, spatial=True) if r['features']]
matrix = np.asarray([vector(r['features'], FEATURE_SETS['enhanced+spatial+reference']) for r in rows])
print(json.dumps({'rows':len(rows), 'shape':list(matrix.shape),
                  'sha256': hashlib.sha256(matrix.tobytes()).hexdigest(), 'finite':bool(np.isfinite(matrix).all())}))
""" % str(ROOT)
    reports = {}
    for name, source in [('before', HERE/'host-backup'), ('after', ROOT)]:
        command = 'import sys; sys.path.insert(0, '+repr(str(source))+');\n'+code
        process = subprocess.run([sys.executable, '-c', command], cwd=ROOT,
                                 check=True, capture_output=True, text=True)
        reports[name] = json.loads(process.stdout)
    reports['exact_match'] = reports['before'] == reports['after']
    assert reports['exact_match'], reports
    return reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind', choices=('resources', 'rf', 'temporal_rf', 'cnn', 'raw-parity', 'feature-parity'))
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if args.kind == 'resources':
        result = {'platform': platform.platform(), 'python': platform.python_version(), 'pi': 'Not measured'}
        for kind in ('rf', 'temporal_rf', 'cnn'):
            process = subprocess.run([sys.executable, str(Path(__file__).resolve()), kind],
                                     check=True, capture_output=True, text=True)
            result[kind] = json.loads(process.stdout)
    elif args.kind == 'raw-parity':
        result = raw_parity()
    elif args.kind == 'feature-parity':
        result = feature_parity()
    else:
        result = resource_check(args.kind)
    if args.output:
        with args.output.open('x') as f:
            f.write(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
