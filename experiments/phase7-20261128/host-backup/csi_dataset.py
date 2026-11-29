"""Load raw CSI recordings and labeled sessions into fixed windows. Never modifies inputs."""
import csv
import json
import math
from pathlib import Path

from csi_collect import ALL_LABELS, read_jsonl, recording_status, usable
from csi_features import WINDOW_S, WINDOW_CHOICES, build_reference, select, threshold_baseline, window_features
from csi_packet import decode

HOP_S = 2.0


class AlignmentError(ValueError):
    pass


def load_packets(recording_dir, until_t=None):
    """Join raw CSI rows (packets.csv) with host timing (timing.jsonl) and verify every pairing.

    Features are recomputed from the raw signed I/Q bytes, not from derived values in timing.jsonl.
    """
    recording_dir = Path(recording_dir)
    # For completed labeled intervals in an active capture, read timing first:
    # its rows are written AFTER their CSV rows. Never ingest later unlabeled data.
    timing = None
    if until_t is not None:
        timing = []
        with (recording_dir/'timing.jsonl').open() as file:
            for line in file:
                record = json.loads(line)
                if record['t'] > until_t:
                    break
                timing.append(record)
    rows = []
    header = None
    with (recording_dir/'packets.csv').open(newline='') as file:
        for values in csv.reader(file):
            if timing is not None and len(rows) == len(timing):
                break
            if values and values[0] == 'type':
                header = values
            elif values and values[0] == 'CSI_DATA':
                if header is None or len(values) != len(header):
                    raise AlignmentError(f'{recording_dir}: CSI row {len(rows)} has no matching header')
                rows.append(dict(zip(header, values)))
    if timing is None:
        timing = read_jsonl(recording_dir/'timing.jsonl')
    if len(timing) != len(rows):
        raise AlignmentError(f'{recording_dir}: {len(rows)} CSI rows but {len(timing)} timing records')
    packets = []
    for index, (row, record) in enumerate(zip(rows, timing)):
        if record.get('row', index) != index or int(row['id']) != record['id'] or int(row['local_timestamp']) != record['device_us']:
            raise AlignmentError(f'{recording_dir}: timing record {index} does not match CSI row')
        point = decode(row)
        if not math.isfinite(record['t']) or (packets and record['t'] <= packets[-1]['t']):
            raise AlignmentError(f'{recording_dir}: non-increasing or invalid host time at row {index}')
        clock = record.get('device_unwrapped_us')
        if type(clock) is not int or clock % 2**32 != point['device_us']:
            raise AlignmentError(f'{recording_dir}: unwrapped clock does not match raw timestamp at row {index}')
        packets.append({'t': record['t'], 'id': point['id'], 'rssi': point['rssi'], 'channel': point['channel'],
                        'device_unwrapped_us': clock, 'spectrum': point['spectrum'],
                        'device_us': point['device_us'], 'first_word_invalid': point['first_word_invalid'],
                        'amplitudes': point['amplitudes'],
                        'receiver_id': record.get('receiver_id'), 'source_mac': row['mac'].lower(),
                        'host_monotonic_ns': record.get('host_monotonic_ns'),
                        'packet_format': {k: int(row[k]) for k in ('sig_mode', 'bandwidth', 'len', 'stbc')}})
    return packets


def verify_raw(recording_dir):
    """Check that every accepted serial CSI line is preserved exactly in packets.csv and has host timing."""
    recording_dir = Path(recording_dir)
    serial_rows = []
    with (recording_dir/'serial.txt').open(errors='replace') as file:
        for line in file:
            if line.startswith('CSI_DATA,'):
                serial_rows.append(next(csv.reader([line.strip()])))
    report = {'recording': str(recording_dir), 'serial_csi_lines': len(serial_rows)}
    try:
        packets = load_packets(recording_dir)
    except AlignmentError as exc:
        report.update(ok=False, error=str(exc))
        return report
    with (recording_dir/'packets.csv').open(newline='') as file:
        csv_rows = [values for values in csv.reader(file) if values and values[0] == 'CSI_DATA']
    remaining = iter(serial_rows)
    matched = 0
    for values in csv_rows:
        for candidate in remaining:
            if candidate == values:
                matched += 1
                break
    report.update(csv_rows=len(csv_rows), timed_packets=len(packets), rows_identical_to_serial=matched,
                  rejected_serial_lines=len(serial_rows) - matched, iq_values_per_row=256,
                  ok=matched == len(csv_rows) == len(packets))
    return report


def load_sessions(dataset_dir):
    sessions = {}
    for path in sorted(Path(dataset_dir).glob('*/session.json')):
        meta = json.loads(path.read_text())
        if meta['session_id'] != path.parent.name or meta['session_id'] in sessions:
            raise ValueError(f'Session ID does not match its directory: {path}')
        records = read_jsonl(path.parent/'labels.jsonl')
        meta['recordings'] = sorted(recording_status(records).values(), key=lambda r: r['recording_id'])
        meta['events'] = records
        sessions[meta['session_id']] = meta
    return sessions


def interval_manifest(sessions, session_ids, root):
    spans = []
    seen = set()
    for sid in session_ids:
        meta = sessions[sid]
        for record in meta['recordings']:
            source = str((Path(root)/record['recording_dir']).resolve())
            rid = record['recording_id']
            if rid in seen or record['session_id'] != sid:
                raise ValueError(f'Duplicate or mismatched recording ID: {rid}')
            seen.add(rid)
            ref = record['reference']
            bounds = [ref['start_t'], ref['end_t'], record['capture_start_t'],
                      record['usable_start_t'], record['usable_end_t'], record['capture_end_t']]
            if not all(math.isfinite(v) for v in bounds) or not (
                    bounds[0] < bounds[1] < bounds[2] < bounds[3] < bounds[4] < bounds[5]):
                raise ValueError(f'{rid}: invalid transition bounds or reference overlaps capture')
            if not any(e['event'] == 'reference_completed' and e.get('reference') == ref
                       and str((Path(root)/e['recording_dir']).resolve()) == source for e in meta['events']):
                raise ValueError(f'{rid}: reference must be recorded in this session and raw recording')
            for kind, begin, end in (('capture', bounds[2], bounds[5]), ('reference', bounds[0], bounds[1])):
                spans.append({'source': source, 'session_id': sid, 'recording_id': rid,
                              'kind': kind, 'start': begin, 'end': end})
    return spans


def validate_intervals(spans):
    """References may be shared within a session, never across sessions or with labeled captures."""
    for i, a in enumerate(spans):
        for b in spans[i + 1:]:
            if a['source'] != b['source']:
                continue
            if a['kind'] == b['kind'] == 'reference' and a['session_id'] == b['session_id']:
                continue
            if max(a['start'], b['start']) < min(a['end'], b['end']):
                raise ValueError(f'Leakage: overlapping {a["kind"]}/{b["kind"]} intervals in '
                                 f'{a["session_id"]} and {b["session_id"]}')


class PacketCache:
    def __init__(self, root):
        self.root = Path(root)
        self.cache = {}
        self.bounds = {}

    def require(self, recording_dir, end_t):
        path = (self.root/recording_dir).resolve()
        if end_t > self.bounds.get(path, -math.inf):
            self.bounds[path] = end_t
            self.cache.pop(path, None)

    def get(self, recording_dir):
        path = Path(recording_dir)
        path = (path if path.is_absolute() else self.root/path).resolve()
        if path not in self.cache:
            self.cache[path] = load_packets(path, until_t=self.bounds.get(path))
        return self.cache[path]


def recording_reference(record, packets, baseline_s=None):
    ref = record['reference']
    inside = [p for p in packets if ref['start_t'] <= p['t'] <= ref['end_t']]
    reference = build_reference(inside, duration_s=baseline_s or ref.get('duration_s'))
    if reference['end_t'] >= record['capture_start_t']:
        raise ValueError(f'{record["recording_id"]}: reference overlaps labeled data')
    return reference


def windows(sessions, session_ids, root, hop_s=HOP_S, window_s=WINDOW_S, cache=None, baseline_s=None,
            enhanced=False, aligned_end_offset=None, spatial=False):
    """Windows strictly inside each recording's guarded span; invalid windows are kept with reasons."""
    if hop_s <= 0 or window_s not in WINDOW_CHOICES:
        raise ValueError('Use a positive hop and a 2-, 4-, 8-, or 12-second window')
    validate_intervals(interval_manifest(sessions, list(sessions), root))
    cache = cache or PacketCache(root)
    for sid in session_ids:
        for record in sessions[sid]['recordings']:
            if usable(record):
                cache.require(record['recording_dir'], record['usable_end_t'])
    out = []
    for session_id in session_ids:
        for record in sessions[session_id]['recordings']:
            if not usable(record):
                continue
            if record['label'] not in ALL_LABELS:
                raise ValueError(f'Unknown label {record["label"]}')
            packets = cache.get(record['recording_dir'])
            reference = recording_reference(record, packets, baseline_s)
            start = record['usable_start_t'] + (aligned_end_offset - window_s if aligned_end_offset else 0)
            while start + window_s <= record['usable_end_t'] + 1e-9:
                end = start + window_s
                quality, features = window_features(packets, start, end, reference, enhanced=enhanced,
                                                    spatial=spatial)
                baseline = threshold_baseline(packets, start, end, reference) if features else (None, None)
                out.append({'session_id': session_id, 'recording_id': record['recording_id'], 'label': record['label'],
                            'source': str((Path(root)/record['recording_dir']).resolve()),
                            'person_id': record['person_id'], 'position': record['position'], 'start_t': start,
                            'scenario': record.get('scenario'), 'speed': record.get('speed'),
                            'participant_ids': record.get('participant_ids', [record['person_id']]),
                            'end_t': end, 'quality': quality, 'features': features, 'baseline': baseline[0],
                            'baseline_fraction': baseline[1], 'packets': select(packets, start, end) if features else None,
                            'reference': reference})
                start += hop_s
    return out
