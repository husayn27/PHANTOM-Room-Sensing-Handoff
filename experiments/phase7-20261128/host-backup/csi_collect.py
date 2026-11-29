"""Guided labeled recording for presence classes. Labels reference raw packets by host time.

Labels are appended to <dataset>/<session>/labels.jsonl. Raw CSI stays in the collector's
recordings/live-* directory; nothing is copied, re-encoded or deleted.
"""
import json
import random
import re
from datetime import datetime
from pathlib import Path
from csi_baseline import BASELINE_DURATIONS

LABELS = ('EMPTY', 'PERSON_STANDING', 'PERSON_WALKING')
ALL_LABELS = LABELS + ('TWO_PEOPLE',)
TWO_SCENARIOS = ('BOTH_STANDING', 'ONE_WALKING', 'BOTH_WALKING')
SPEEDS = ('slow', 'normal', 'brisk')
ORIENTATIONS = ('toward RX', 'toward TX', 'sideways to link')
POSITIONS = {
    'EMPTY': ('none: room empty, operator outside',),
    'PERSON_STANDING': ('S1 midpoint, on the TX-RX line', 'S2 1 m from TX, on the line', 'S3 1 m from RX, on the line',
                        'S4 midpoint, 1 m to the left of the line', 'S5 midpoint, 1 m to the right of the line'),
    'PERSON_WALKING': ('W1 back and forth across the line at midpoint', 'W2 back and forth parallel to the line, 1 m away',
                       'W3 loop around both boards'),
    'TWO_PEOPLE': ('T1 A at midpoint on line; B 1 m left; walkers cross line on separated tracks',
                   'T2 A 1 m from TX; B 1 m from RX; walkers parallel to link on opposite sides',
                   'T3 A 1 m left of midpoint; B 1 m right; walkers loop on opposite sides, no contact'),
}
INSTRUCTIONS = {
    'EMPTY': 'Leave the room and close the door. Nobody may enter until the end tone.',
    'PERSON_STANDING': 'Stand at the marked position in the displayed orientation, arms relaxed. Breathe normally; do not walk.',
    'PERSON_WALKING': 'Walk the marked path continuously at the displayed pace until the end tone.',
    'TWO_PEOPLE': 'Use the displayed activity combination. A is the first participant, B the second. Keep safe separation and do not touch boards.',
}
TARGET_PER_CLASS = 30
CAPTURE_SECONDS = 30
GUARD_SECONDS = 2
PREP_SECONDS = 15
REFERENCE_PREP_SECONDS = 15
NOMINAL_RATE_HZ = 5.0
MIN_CAPTURE_FRACTION = 0.8
ID_PATTERN = re.compile(r'^[A-Za-z0-9_-]{1,40}$')


def schedule(per_class, seed, offset=0, labels=LABELS):
    """Block-randomized order so each block of three holds one of each class; limits drift/label confounding."""
    rng = random.Random(seed)
    items = []
    for block in range(per_class):
        order = list(labels)
        rng.shuffle(order)
        for label in order:
            positions = POSITIONS[label]
            position_index = (offset + block // 3) if label == 'TWO_PEOPLE' else (offset + block)
            items.append({'label': label, 'position': positions[position_index % len(positions)],
                          'speed': SPEEDS[(offset + block) % len(SPEEDS)],
                          'orientation': ORIENTATIONS[(offset + block) % len(ORIENTATIONS)],
                          'scenario': TWO_SCENARIOS[(offset + block) % 3] if label == 'TWO_PEOPLE' else None})
    return items


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def recording_status(records):
    """Latest status per recording id, so later flags override completions."""
    status = {}
    for record in records:
        if record.get('event') == 'recording_completed':
            status[record['recording_id']] = dict(record)
        elif record.get('event') == 'recording_flagged' and record['recording_id'] in status:
            status[record['recording_id']]['flagged'] = record['reason']
    return status


def usable(record):
    return record.get('quality_ok') and not record.get('flagged')


def dataset_counts(dataset_dir):
    counts = {label: 0 for label in ALL_LABELS}
    sessions = {}
    for labels in sorted(Path(dataset_dir).glob('*/labels.jsonl')):
        per = {label: 0 for label in ALL_LABELS}
        for record in recording_status(read_jsonl(labels)).values():
            if usable(record):
                counts[record['label']] += 1
                per[record['label']] += 1
        sessions[labels.parent.name] = per
    return {'total': counts, 'sessions': sessions, 'target_per_class': TARGET_PER_CLASS}


class Collection:
    def __init__(self, dataset_dir, recording_dir, root, on_event=None):
        self.on_event = on_event
        self.dataset_dir = Path(dataset_dir)
        self.recording_dir = Path(recording_dir)
        self.root = Path(root)
        self.session = None
        self.pending = []
        self.active = None
        self.reference = None
        self.last_completed = None
        self.message = None

    def _rel(self):
        try:
            return str(self.recording_dir.resolve().relative_to(self.root.resolve()))
        except ValueError:
            return str(self.recording_dir.resolve())

    def _write(self, kind, **values):
        record = {'event': kind, 'session_id': self.session['session_id'], 'wall_time': datetime.now().astimezone().isoformat(),
                  'recording_dir': self._rel(), **values}
        with (self.dataset_dir/self.session['session_id']/'labels.jsonl').open('a') as file:
            file.write(json.dumps(record) + '\n')
        if self.on_event:
            self.on_event(record)
        return record

    def start_session(self, params, now):
        if self.active:
            raise ValueError('Finish or abort the active step first')
        if self.session:
            raise ValueError('End the current session before starting another')
        session_id = str(params.get('session_id', '')).strip()
        person_id = str(params.get('person_id', '')).strip()
        layout_id = str(params.get('layout_id', '')).strip()
        for name, value in (('Session ID', session_id), ('Person ID', person_id), ('Layout ID', layout_id)):
            if not ID_PATTERN.match(value):
                raise ValueError(f'{name} must be 1-40 letters, digits, - or _')
        folder = self.dataset_dir/session_id
        if (folder/'session.json').exists():
            if not params.get('resume'):
                raise ValueError(f'Session {session_id} exists. Tick resume to continue it, or choose a new ID.')
            meta = json.loads((folder/'session.json').read_text())
            if meta['person_id'] != person_id or meta['layout_id'] != layout_id:
                raise ValueError('Resumed session must keep its person and layout IDs')
        else:
            per_class = int(params.get('per_class', 5))
            if not 1 <= per_class <= 10:
                raise ValueError('Recordings per class must be 1-10 per session')
            labels = ALL_LABELS if params.get('include_two') else LABELS
            second = str(params.get('second_person_id', '')).strip()
            if 'TWO_PEOPLE' in labels and (not ID_PATTERN.fullmatch(second) or second == person_id):
                raise ValueError('Two-person sessions need a different valid second participant ID')
            meta = {'session_id': session_id, 'person_id': person_id, 'layout_id': layout_id,
                    'second_person_id': second if 'TWO_PEOPLE' in labels else None,
                    'notes': str(params.get('notes', ''))[:500], 'per_class': per_class,
                    'seed': random.SystemRandom().randrange(2**31), 'created': datetime.now().astimezone().isoformat(),
                    'capture_seconds': CAPTURE_SECONDS, 'guard_seconds': GUARD_SECONDS, 'labels': labels}
            meta['schedule'] = schedule(per_class, meta['seed'], offset=len(list(self.dataset_dir.glob('*/session.json'))), labels=labels)
            folder.mkdir(parents=True, exist_ok=False)
            (folder/'session.json').write_text(json.dumps(meta, indent=2) + '\n')
        self.session = meta
        records = read_jsonl(folder/'labels.jsonl')
        done = recording_status(records)
        remaining = list(meta['schedule'])
        for record in done.values():
            if usable(record):
                match = next((i for i, item in enumerate(remaining) if item['label'] == record['label']), None)
                if match is not None:
                    remaining.pop(match)
        self.pending = remaining
        self.reference = None
        self.last_completed = None
        self.message = 'Record an empty-room reference before the first recording.'
        self._write('session_started', resumed=bool(done), t=now, person_id=person_id, layout_id=layout_id)
        return {'session_id': session_id, 'resumed': bool(done)}

    def end_session(self, now):
        if not self.session:
            raise ValueError('No session')
        if self.active:
            raise ValueError('Finish or abort the active step first')
        self._write('session_ended', t=now, remaining=len(self.pending))
        self.session, self.pending, self.reference, self.last_completed = None, [], None, None
        self.message = 'Session ended.'

    def request_reference(self, now, duration_s=10):
        if duration_s not in BASELINE_DURATIONS:
            raise ValueError('Baseline duration must be 10 or 30 seconds')
        if not self.session:
            raise ValueError('Start a session first')
        if self.active:
            raise ValueError('Another step is active')
        self.reference = None
        self.active = {'kind': 'reference', 'phase': 'prep', 'prep_start': now, 'capture_start': now + REFERENCE_PREP_SECONDS,
                       'duration_s': duration_s}
        self.message = 'Leave the room now. The empty-room reference starts after the countdown.'

    def reference_started(self, now):
        self.active['phase'] = 'capture'
        self.active['capture_start'] = now

    def reference_completed(self, info, now):
        self.active = None
        self.reference = {'reference_id': f'{self.session["session_id"]}-ref-{now:.3f}', **info}
        self._write('reference_completed', t=now, reference=self.reference)
        self.message = 'Empty-room reference recorded. You may return.'

    def reference_failed(self, reason, now):
        active = self.active or {}
        self.active = None
        self.reference = None
        self._write('reference_failed', t=now, reason=reason, duration_s=active.get('duration_s'),
                    capture_start_t=active.get('capture_start'), capture_end_t=now)
        self.message = f'Reference failed: {reason}'

    def start_recording(self, position, now):
        if not self.session:
            raise ValueError('Start a session first')
        if self.active:
            raise ValueError('Another step is active')
        if self.reference is None:
            raise ValueError('Record an empty-room reference first')
        if not self.pending:
            raise ValueError('Session schedule complete')
        item = self.pending[0]
        position = str(position or item['position']).strip()
        if position not in POSITIONS[item['label']]:
            raise ValueError(f'{position!r} is not a defined {item["label"]} position')
        capture_start = now + PREP_SECONDS
        self.active = {'kind': 'recording', 'phase': 'prep', 'label': item['label'], 'position': position,
                       'scenario': item.get('scenario'), 'speed': item.get('speed', 'normal'),
                       'orientation': item.get('orientation', 'toward RX'),
                       'prep_start': now, 'capture_start': capture_start, 'capture_end': capture_start + CAPTURE_SECONDS,
                       'packets': 0, 'counter_gaps': 0, 'last_id': None, 'wall_start': None}
        scenario = item.get('scenario')
        detail = {'BOTH_STANDING': 'Both stand at their marks.',
                  'ONE_WALKING': 'A stands still at the mark; B walks the marked route.',
                  'BOTH_WALKING': 'Both walk their separate marked routes.'}.get(scenario, '')
        self.message = f'{INSTRUCTIONS[item["label"]]} {detail} Pace: {self.active["speed"]}. Standing orientation: {self.active["orientation"]}.'

    def add(self, point):
        active = self.active
        if active and active['kind'] == 'recording' and active['capture_start'] + GUARD_SECONDS <= point['t'] < active['capture_end'] - GUARD_SECONDS:
            active['packets'] += 1
            if active['last_id'] is not None:
                active['counter_gaps'] += max(0, point['id'] - active['last_id'] - 1)
            active['last_id'] = point['id']

    def tick(self, now):
        """Advance timed phases. Returns 'begin_reference' when the collector should start calibrating."""
        active = self.active
        if not active:
            return None
        if active['kind'] == 'reference':
            if active['phase'] == 'prep' and now >= active['capture_start']:
                return 'begin_reference'
            return None
        if active['phase'] == 'prep' and now >= active['capture_start']:
            active['phase'] = 'capture'
            active['wall_start'] = datetime.now().astimezone().isoformat()
        elif active['phase'] == 'capture' and now >= active['capture_end']:
            self._complete(now)
        return None

    def _complete(self, now):
        active, self.active = self.active, None
        usable_seconds = CAPTURE_SECONDS - 2 * GUARD_SECONDS
        expected = usable_seconds * NOMINAL_RATE_HZ
        quality_ok = active['packets'] >= MIN_CAPTURE_FRACTION * expected
        done = recording_status(read_jsonl(self.dataset_dir/self.session['session_id']/'labels.jsonl'))
        recording_id = f'{self.session["session_id"]}-R{len(done) + 1:03d}'
        record = self._write(
            'recording_completed', recording_id=recording_id, label=active['label'],
            person_id='none' if active['label'] == 'EMPTY' else self.session['person_id'],
            participant_ids=[] if active['label'] == 'EMPTY' else (
                [self.session['person_id'], self.session['second_person_id']] if active['label'] == 'TWO_PEOPLE'
                else [self.session['person_id']]),
            scenario=active.get('scenario'), speed=active.get('speed'), orientation=active.get('orientation'),
            layout_id=self.session['layout_id'], position=active['position'],
            prep_start_t=active['prep_start'], capture_start_t=active['capture_start'], capture_end_t=active['capture_end'],
            usable_start_t=active['capture_start'] + GUARD_SECONDS, usable_end_t=active['capture_end'] - GUARD_SECONDS,
            guard_seconds=GUARD_SECONDS, wall_capture_start=active['wall_start'], wall_capture_end=datetime.now().astimezone().isoformat(),
            packets_usable=active['packets'], expected_packets_usable=expected, counter_gaps=active['counter_gaps'],
            quality_ok=quality_ok, reference=self.reference, t=now)
        self.pending.pop(0)
        if not quality_ok:
            self.pending.append({k: active.get(k) for k in ('label', 'position', 'scenario', 'speed', 'orientation')})
            self.message = f'Too few packets ({active["packets"]}/{expected:.0f}). This recording will be repeated later.'
        else:
            self.message = 'Recording saved. Return to the laptop.'
        self.last_completed = record

    def abort(self, reason, now):
        """Abort the active step. A lost reference stops the session from recording until re-referenced."""
        active, self.active = self.active, None
        if not active:
            return None
        record = self._write('recording_aborted' if active['kind'] == 'recording' else 'reference_failed',
                             label=active.get('label'), position=active.get('position'), reason=reason, t=now)
        self.message = f'Stopped: {reason}'
        return record

    def reference_lost(self, reason, now):
        if not self.session:
            return None
        record = self.abort(reason, now)
        if self.reference is not None:
            record = self._write('reference_invalidated', reason=reason, reference_id=self.reference['reference_id'], t=now)
            self.reference = None
            self.message = f'{reason} Record a new empty-room reference.'
        return record

    def flag_last(self, reason, now):
        if self.active:
            raise ValueError('Finish or abort the active step before discarding')
        if not self.session or not self.last_completed:
            raise ValueError('No completed recording to discard in this session')
        record = self.last_completed
        self._write('recording_flagged', recording_id=record['recording_id'], reason=str(reason or 'operator discarded')[:200], t=now)
        if record['quality_ok']:
            self.pending.append({k: record.get(k) for k in ('label', 'position', 'scenario', 'speed', 'orientation')})
        self.last_completed = None
        self.message = f'{record["recording_id"]} excluded and re-queued.'

    def state(self, now):
        active = self.active
        result = {'session': None if not self.session else {k: self.session[k] for k in ('session_id', 'person_id', 'layout_id', 'per_class')},
                  'reference': None if not self.reference else {k: self.reference.get(k) for k in ('reference_id', 'packets', 'noise_db', 'threshold_db', 'duration_s')},
                  'pending': self.pending[:6], 'remaining': len(self.pending), 'message': self.message,
                  'counts': dataset_counts(self.dataset_dir), 'positions': POSITIONS, 'instructions': INSTRUCTIONS,
                  'capture_seconds': CAPTURE_SECONDS, 'guard_seconds': GUARD_SECONDS, 'prep_seconds': PREP_SECONDS,
                  'last_completed': None if not self.last_completed else {k: self.last_completed[k] for k in ('recording_id', 'label', 'position', 'quality_ok', 'packets_usable')},
                  'active': None}
        if active:
            phase = active['phase']
            end = active['capture_start'] if phase == 'prep' else active.get('capture_end', active['capture_start'] + active.get('duration_s', 10))
            guard = active['kind'] == 'recording' and phase == 'capture' and not (
                active['capture_start'] + GUARD_SECONDS <= now < active['capture_end'] - GUARD_SECONDS)
            result['active'] = {'kind': active['kind'], 'phase': phase, 'label': active.get('label'),
                                'duration_s': active.get('duration_s'), 'scenario': active.get('scenario'),
                                'speed': active.get('speed'), 'orientation': active.get('orientation'),
                                'position': active.get('position'), 'remaining_s': max(0, end - now), 'in_guard': guard,
                                'packets': active.get('packets')}
        return result
