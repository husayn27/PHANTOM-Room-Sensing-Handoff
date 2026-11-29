"""Compare protected files and source snapshots; emit reproducible local manifests."""
import difflib
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name('outputs')
BACKUP = Path(__file__).with_name('host-backup')
sys.path.insert(0, str(ROOT))


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


protected = json.loads((OUT/'protected_checksums.json').read_text())
changed_data = [name for name, digest in protected.items()
                if not (ROOT/name).is_file() or sha(ROOT/name) != digest]
backup = json.loads((BACKUP/'checksums.json').read_text())
changed_host = [name for name, digest in backup.items() if (ROOT/name).exists() and sha(ROOT/name) != digest]
diff = ''.join(''.join(difflib.unified_diff((BACKUP/name).read_text().splitlines(True),
                                          (ROOT/name).read_text().splitlines(True),
                                          fromfile='host-backup/'+name, tofile=name))
               for name in changed_host)
(OUT/'host-changes.diff').write_text(diff)
new_host = sorted(p.name for pattern in ('*.py', '*.html', '*.cjs') for p in ROOT.glob(pattern)
                  if p.name not in backup)
source_files = [ROOT/name for name in changed_host + new_host] + list(Path(__file__).parent.glob('*.py'))
result = {'protected_files_checked': len(protected), 'changed_or_missing_protected_files': changed_data,
          'modified_host_files_since_snapshot': changed_host, 'added_host_files_since_snapshot': new_host,
          'final_code_sha256': {str(p.relative_to(ROOT)): sha(p) for p in source_files},
          'report_sha256': sha(ROOT/'OVERNIGHT_PHASE2_RESULTS.md')}
originals = ROOT/'experiments/overnight-20261119/outputs-preserved-original'
current = ROOT/'experiments/overnight-20261119/outputs'
result['reproduction'] = {}
for name in ('p1_forensic_standing.json', 'p1b_timeline.json', 'p1c_signature.json',
             'p2_feature_benchmark.json', 'p3_baselines.json', 'p4_models.json'):
    a, b = json.loads((originals/name).read_text()), json.loads((current/name).read_text())
    def strip_timings(value):
        if isinstance(value, dict):
            return {k: strip_timings(v) for k, v in value.items() if k not in ('loro_seconds', 'latency_ms')}
        if isinstance(value, list):
            return [strip_timings(v) for v in value]
        return value
    result['reproduction'][name] = {
        'byte_identical': sha(originals/name) == sha(current/name),
        'metrics_equal_excluding_timing': strip_timings(a) == strip_timings(b)}

# Explain the small independent-verification discrepancy without calling it rounding.
import numpy as np
from csi_dataset import load_packets
from csi_metrics import reference_from, compare
packets = load_packets(ROOT/'recordings/live-20261118-235845', until_t=918)
ref_span = (473.1511626249412, 483.19892312493175)
standing = [p for p in packets if 511.6152374589583 <= p['t'] < 537.6152374589583]
boundary = {}
for inclusive in (False, True):
    ref = [p for p in packets if ref_span[0] <= p['t'] and
           (p['t'] <= ref_span[1] if inclusive else p['t'] < ref_span[1])]
    vec, _, _ = reference_from([p['spectrum'] for p in ref])
    boundary[str(inclusive)] = {'reference_packets': len(ref),
        'standing_shape_median_db': float(np.median([compare(p['spectrum'], vec)['shape_db'] for p in standing]))}
result['reference_end_inclusive_sensitivity'] = boundary
(OUT/'final_manifest.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps({k: v for k, v in result.items() if k != 'final_code_sha256'}, indent=2))
if changed_data or not all(r['metrics_equal_excluding_timing'] for r in result['reproduction'].values()):
    raise SystemExit('Preservation or reproduction mismatch')
