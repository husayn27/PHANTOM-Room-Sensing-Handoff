"""Amplitude-only channel comparison with an explicit, fixed reference interval."""
import math
import statistics
from csi_baseline import BASELINE_DURATIONS, assess_baseline

CARRIERS = tuple(range(-28, 0)) + tuple(range(1, 29))


def median(values):
    return statistics.median(values)


def rms(values):
    return math.sqrt(sum(x * x for x in values) / len(values))


def spectrum(payload):
    return [math.hypot(payload[2 * (64 + k % 64)], payload[2 * (64 + k % 64) + 1]) for k in CARRIERS]


def decibels(amps):
    return [20 * math.log10(max(1.0, value)) for value in amps]


def compare(amps, reference):
    delta = [a - b for a, b in zip(decibels(amps), reference)]
    level = median(delta)
    shape = [value - level for value in delta]
    return {'level_db': level, 'shape_db': rms(shape), 'delta_db': delta, 'residual_db': shape}


def reference_from(spectra):
    """Median dB reference, its own pattern-noise level and the change threshold used by the monitor."""
    reference = [median(column) for column in zip(*(decibels(a) for a in spectra))]
    scores = [compare(a, reference)['shape_db'] for a in spectra]
    noise = median(scores)
    mad = median([abs(s - noise) for s in scores])
    limit = max(1.0, noise + 6 * 1.4826 * mad, sorted(scores)[int(.95 * (len(scores) - 1))] * 1.5)
    return reference, noise, limit


class Calibration:
    def __init__(self):
        self.reset()

    def reset(self):
        self.duration_s = 10
        self.baseline_quality = None
        self.baseline_points = []
        self.started = None
        self.samples = []
        self.reference = None
        self.limit = None
        self.noise = None
        self.quality = None
        self.channel = None
        self.last_t = None
        self.recent = []

    def begin(self, now, duration_s=10):
        if duration_s not in BASELINE_DURATIONS:
            raise ValueError('Baseline duration must be 10 or 30 seconds')
        self.reset()
        self.duration_s = duration_s
        self.started = now

    def add(self, point):
        now = point['t']
        if self.channel is not None and (point['channel'] != self.channel or (self.last_t is not None and now - self.last_t > 2)):
            self.reset()
        self.channel, self.last_t = point['channel'], now
        if self.started is not None and self.reference is None:
            self.samples.append((now, point['spectrum']))
            self.baseline_points.append(point)
            if now - self.samples[0][0] >= self.duration_s:
                self.baseline_quality = assess_baseline(self.baseline_points, self.duration_s)
                if not self.baseline_quality['accepted']:
                    self.quality = '; '.join(self.baseline_quality['reasons'])
                    self.started = None
                    self.samples = []
                else:
                    self.reference, self.noise, self.limit = reference_from([a for _, a in self.samples])
                    self.quality = 'Reference was variable. Keep the scene still and repeat.' if self.noise > 2 else 'Reference ready'
        if self.reference is None:
            return None
        result = compare(point['spectrum'], self.reference)
        self.recent.append((now, result['shape_db']))
        self.recent = [(t, s) for t, s in self.recent if now - t <= 1]
        # A one-second median suppresses isolated packet spikes. It is a channel-change indicator.
        result['score_db'] = median([s for _, s in self.recent])
        result['changed'] = result['score_db'] > self.limit
        return result

    def state(self):
        return {'ready': self.reference is not None, 'collecting': self.started is not None and self.reference is None,
                'seconds': 0 if not self.samples else min(self.duration_s, self.samples[-1][0] - self.samples[0][0]),
                'duration_s': self.duration_s, 'baseline_quality': self.baseline_quality,
                'packets': len(self.samples), 'threshold_db': self.limit, 'noise_db': self.noise,
                'message': self.quality, 'reference_db': self.reference}
