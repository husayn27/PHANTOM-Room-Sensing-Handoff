"""Shared causal inference step used by both USB live capture and offline replay.

Stdlib-only unless a trained classifier is explicitly supplied.
"""
import time

from csi_packet import packet_error
from csi_quality import assess_signal

MODES = ('live', 'replay', 'simulation')


def inference_step(packets, now, motion, classifier=None, baseline=None, connected=True,
                   receiver_id=None, mode='live'):
    if mode not in MODES:
        raise ValueError('Unknown acquisition mode')
    began = time.perf_counter()
    window = max(4., classifier.bundle['window_s']) if classifier else 4.
    health = assess_signal(packets, now, baseline, window, connected, receiver_id)
    # Preserve order. Never sort away time reversals or accept future samples.
    points = [p for p in packets if not packet_error(p) and now-window <= p['t'] < now]
    usable = points if health['valid'] else []
    provisional = motion.update(usable, now)
    prediction = classifier.update(usable, now) if classifier else None
    return {'t': now, 'mode': mode, 'receiver_id': receiver_id, 'health': health,
            'provisional': provisional, 'trained': prediction,
            'latency_ms': (time.perf_counter()-began)*1000,
            'label': prediction['label'] if prediction and prediction.get('label') else 'UNKNOWN',
            'confidence_kind': 'uncalibrated_model_score' if classifier else 'unavailable'}
