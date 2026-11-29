"""Read-only label/schedule/raw audit. Never edits or invents labels."""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from csi_collect import usable
from csi_dataset import load_sessions, verify_raw, interval_manifest, validate_intervals

out, sources = {}, set()
for name in ('presence', 'presence-fixed-scale'):
    dataset = ROOT/'datasets'/name
    sessions = load_sessions(dataset)
    spans = interval_manifest(sessions, list(sessions), ROOT)
    validate_intervals(spans)
    split_path = dataset/'split.json'
    result = {'split': json.loads(split_path.read_text()) if split_path.exists() else None, 'sessions': {}}
    for sid, meta in sessions.items():
        records = meta['recordings']
        completed = [r for r in records if usable(r)]
        result['sessions'][sid] = {
            'usable': dict(Counter(r['label'] for r in completed)), 'records': len(records),
            'events': len(meta['events']), 'last_event': meta['events'][-1]['event'] if meta['events'] else None,
            'scheduled': dict(Counter(r['label'] for r in meta['schedule'])),
            'remaining': len(meta['schedule']) - len(completed),
            'orientation_counts': dict(Counter(r.get('orientation') for r in completed)),
            'recording_quality': [{k: r.get(k) for k in (
                'recording_id', 'label', 'packets_usable', 'expected_packets_usable',
                'counter_gaps', 'guard_seconds', 'quality_ok', 'flagged')} for r in records],
            'schedule': meta['schedule'],
        }
        sources.update(r['recording_dir'] for r in records)
    out[name] = result
out['raw_verification'] = [verify_raw(ROOT/p) for p in sorted(sources)]
out['adjacent_span_warning'] = (
    'R001 comparison span 483.199-498.199 overlaps prep beginning 494.615 by 3.584 s. '
    'Occupancy is not labeled during that span; it must not be described as verified EMPTY.')
out['immutable_data'] = 'No captures, labels, split files, firmware or checkpoints modified.'
path = Path(__file__).with_name('outputs')/'q8_data.json'
path.write_text(json.dumps(out, indent=2)+'\n')
print(json.dumps({k: v for k, v in out.items() if k not in ('presence', 'presence-fixed-scale')}, indent=2))
