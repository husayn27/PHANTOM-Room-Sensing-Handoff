"""Guided placement evaluation with a model frozen before validation intervals."""
import math
import statistics

STEPS = (('clear', 'training'), ('objects', 'training'),
         ('clear', 'validation'), ('objects', 'validation'),
         ('clear', 'validation'), ('objects', 'validation'))
SETTLE_SECONDS = 8
CAPTURE_SECONDS = 15
MIN_PACKETS_PER_SECOND = 3
MIN_VALID_SECONDS = 10
MIN_SEPARATION = 3.0
MIN_ACCURACY = .9


def middle(values):
    return statistics.median(values)


def feature(rows):
    return [middle(row['shape_db'] for row in rows), middle(row['level_db'] for row in rows)]


def percentile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def feature_summary(features):
    if not features:
        return None
    summary = {}
    for index, name in enumerate(('shape_db', 'level_db')):
        values = [row[index] for row in features]
        summary[name] = {'median_db': middle(values),
                         'iqr_db': percentile(values, .75) - percentile(values, .25)}
    return summary


class PlacementTrial:
    def __init__(self):
        self.reset()

    def reset(self, reason=None):
        self.intervals = []
        self.active = None
        self.model = None
        self.error = reason
        self.latest = None
        self.live_samples = []

    def interrupt(self, reason, now):
        if (self.active is None and not self.intervals and self.model is None) or len(self.intervals) == len(STEPS):
            return None
        result = {'reason': reason, 'completed_intervals': len(self.intervals),
                  'model_frozen': self.model is not None}
        if self.active is not None:
            entry = self.active
            score_start = entry['start'] + SETTLE_SECONDS
            elapsed = max(0, min(CAPTURE_SECONDS, now - score_start))
            valid_seconds = sum(1 for second, rows in entry['samples'].items()
                                if second < elapsed and len(rows) >= MIN_PACKETS_PER_SECOND)
            result['active_interval'] = {'label': entry['label'], 'purpose': entry['purpose'],
                                         'score_start': score_start,
                                         'score_end': entry['start'] + SETTLE_SECONDS + CAPTURE_SECONDS,
                                         'expected_seconds': CAPTURE_SECONDS,
                                         'elapsed_scored_seconds': elapsed,
                                         'valid_seconds': valid_seconds,
                                         'missing_seconds': CAPTURE_SECONDS - valid_seconds}
        self.reset(reason)
        return result

    def begin(self, now):
        if self.active is not None:
            raise ValueError('An interval is already recording')
        if len(self.intervals) == len(STEPS):
            raise ValueError('Test complete. Start a new test to repeat it.')
        if self.error:
            raise ValueError(self.error)
        label, purpose = STEPS[len(self.intervals)]
        self.active = {'label': label, 'purpose': purpose, 'start': now, 'samples': {}}

    def predict(self, values):
        distances = {}
        for label, center in self.model['centers'].items():
            distances[label] = math.sqrt(sum(((v - c) / scale)**2 for v, c, scale in zip(values, center, self.model['scales'])))
        margin = distances['clear'] - distances['objects']
        # Ambiguous and out-of-distribution observations abstain.
        if abs(margin) < .5 or min(distances.values()) > self.model['radius']:
            label = 'uncertain'
        else:
            label = 'objects' if margin > 0 else 'clear'
        return {'label': label, 'margin': margin, 'distances': distances}

    def fit(self):
        centers = {entry['label']: feature(entry['windows']) for entry in self.intervals}
        scales = []
        for index, floor in enumerate((.25, .75)):
            deviations = [abs(window[index] - centers[entry['label']][index]) for entry in self.intervals for window in entry['features']]
            scales.append(max(floor, 1.4826 * middle(deviations)))
        separation = math.sqrt(sum(((a-b)/scale)**2 for a,b,scale in zip(centers['clear'],centers['objects'],scales)))
        radius = max(3., max(math.sqrt(sum(((v-c)/scale)**2 for v,c,scale in zip(values,centers[entry['label']],scales))) for entry in self.intervals for values in entry['features']) * 2)
        self.model = {'centers': centers, 'scales': scales, 'separation': separation, 'radius': radius,
                      'method': 'Median one-second pattern and level features; nearest training center; fixed abstention margin'}
        if separation < MIN_SEPARATION:
            self.error = 'Clear and objects training intervals overlap. This placement needs a stronger or steadier response.'

    def add(self, point):
        comparison = point.get('comparison')
        if comparison is None:
            interruption = self.interrupt('Reference lost. Recalibrate and start a new test.', point['t'])
            return {'event': 'trial_interrupted', **interruption} if interruption else None
        if self.model and not self.error:
            self.live_samples.append((point['t'], comparison))
            self.live_samples = [(t,c) for t,c in self.live_samples if point['t']-t <= 1]
            if len(self.live_samples) >= 3:
                self.latest = self.predict(feature([c for _,c in self.live_samples]))
        if self.active is None:
            return None
        elapsed = point['t'] - self.active['start']
        if SETTLE_SECONDS <= elapsed < SETTLE_SECONDS + CAPTURE_SECONDS:
            second = int(elapsed - SETTLE_SECONDS)
            self.active['samples'].setdefault(second, []).append(comparison)
        if elapsed < SETTLE_SECONDS + CAPTURE_SECONDS:
            return None
        entry = self.active
        self.active = None
        # Missing or under-sampled seconds are reported, never counted as a prediction.
        valid = [(second, rows) for second, rows in sorted(entry['samples'].items())
                 if len(rows) >= MIN_PACKETS_PER_SECOND]
        windows = [feature(rows) for _, rows in valid]
        sufficient = len(windows) >= MIN_VALID_SECONDS
        saved = {'label': entry['label'], 'purpose': entry['purpose'], 'start': entry['start'],
                 'score_start': entry['start'] + SETTLE_SECONDS,
                 'score_end': entry['start'] + SETTLE_SECONDS + CAPTURE_SECONDS,
                 'end': point['t'], 'expected_seconds': CAPTURE_SECONDS,
                 'valid_seconds': len(windows), 'missing_seconds': CAPTURE_SECONDS-len(windows),
                 'sufficient': sufficient, 'features': windows,
                 'feature_summary': feature_summary(windows),
                 'windows': [{'second': second, 'start': entry['start'] + SETTLE_SECONDS + second,
                              'end': entry['start'] + SETTLE_SECONDS + second + 1,
                              'packets': len(rows), 'shape_db': values[0], 'level_db': values[1]}
                             for (second, rows), values in zip(valid, windows)]}
        if saved['purpose'] == 'validation':
            saved['predictions'] = [self.predict(values)['label'] for values in windows]
        self.intervals.append(saved)
        if not sufficient:
            self.error = (f'Too few complete seconds in this interval '
                          f'({len(windows)}/{CAPTURE_SECONDS}; need at least {MIN_VALID_SECONDS}). '
                          'Start a new test with a stable stream.')
        elif len(self.intervals) == 2:
            self.fit()
        return {'event': 'trial_interval_completed', 'interval': saved, 'model': self.model,
                'report': self.report(), 'error': self.error}

    def report(self):
        validation = [entry for entry in self.intervals if entry['purpose'] == 'validation']
        if not validation:
            return None
        counts = {label: {'expected_seconds': 0, 'valid_seconds': 0, 'missing_seconds': 0,
                          'correct': 0, 'wrong': 0, 'uncertain': 0}
                  for label in ('clear','objects')}
        interval_results = []
        false_alarms = misses = 0
        for index, entry in enumerate(validation, start=1):
            expected = entry['label']
            predictions = entry['predictions']
            correct = predictions.count(expected)
            wrong = sum(predicted in ('clear', 'objects') and predicted != expected for predicted in predictions)
            uncertain = predictions.count('uncertain')
            interval_false_alarms = predictions.count('objects') if expected == 'clear' else 0
            interval_misses = predictions.count('clear') if expected == 'objects' else 0
            valid_seconds = entry['valid_seconds']
            accuracy = correct / valid_seconds if valid_seconds else None
            false_alarms += interval_false_alarms
            misses += interval_misses
            counts[expected]['expected_seconds'] += entry['expected_seconds']
            counts[expected]['valid_seconds'] += valid_seconds
            counts[expected]['missing_seconds'] += entry['missing_seconds']
            for predicted in predictions:
                counts[expected]['correct' if predicted == expected else 'uncertain' if predicted == 'uncertain' else 'wrong'] += 1
            interval_results.append({'interval': index, 'expected': expected,
                                     'score_start': entry['score_start'], 'score_end': entry['score_end'],
                                     'expected_seconds': entry['expected_seconds'],
                                     'valid_seconds': valid_seconds, 'missing_seconds': entry['missing_seconds'],
                                     'correct': correct, 'wrong': wrong, 'uncertain': uncertain,
                                     'false_alarms': interval_false_alarms, 'misses': interval_misses,
                                     'correct_fraction': accuracy, 'sufficient': entry['sufficient'],
                                     'feature_summary': entry['feature_summary']})
        complete = len(validation) == 4 and all(entry['sufficient'] for entry in validation)
        passed = complete and all(entry['correct_fraction'] is not None and
                                  entry['correct_fraction'] >= MIN_ACCURACY for entry in interval_results)
        return {'complete': complete, 'passed': passed, 'counts': counts,
                'false_alarms': false_alarms, 'misses': misses, 'intervals': interval_results,
                'pass_rule': (f'Training separation >= {MIN_SEPARATION:g}; all four held-out intervals '
                              f'need >= {MIN_VALID_SECONDS}/{CAPTURE_SECONDS} valid seconds and '
                              f'>= {MIN_ACCURACY:.0%} correct among valid seconds. Uncertain seconds are not correct.'),
                'scope': 'Two labeled held-out pairs at this placement. One-second windows are temporally correlated.'}

    def state(self, now):
        index = len(self.intervals)
        label, purpose = STEPS[index] if index < len(STEPS) else (None,None)
        elapsed = now - self.active['start'] if self.active else 0
        return {'step': index + 1, 'total_steps': len(STEPS), 'next_label': label, 'purpose': purpose,
                'active': self.active is not None, 'settling': self.active is not None and elapsed < SETTLE_SECONDS,
                'remaining_s': max(0, SETTLE_SECONDS + CAPTURE_SECONDS-elapsed) if self.active else 0,
                'settle_seconds': SETTLE_SECONDS, 'capture_seconds': CAPTURE_SECONDS,
                'min_packets_per_second': MIN_PACKETS_PER_SECOND,
                'min_valid_seconds': MIN_VALID_SECONDS, 'min_accuracy': MIN_ACCURACY,
                'error': self.error, 'model': self.model, 'latest': self.latest,
                'report': self.report(), 'completed': [{'label':e['label'],'purpose':e['purpose']} for e in self.intervals]}
