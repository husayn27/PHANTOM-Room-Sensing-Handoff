"""Shared signed-I/Q decoder and finite packet checks, stdlib only."""
import json
import math

from csi_metrics import spectrum

CARRIERS = (-20, -10, 10, 20)
TX = '1a:00:00:00:00:00'


def decode(row):
    if row['mac'].lower() != TX or any(int(row[k]) != v for k, v in [
            ('sig_mode', 1), ('bandwidth', 0), ('secondary_channel', 0), ('stbc', 0), ('len', 256)]):
        raise ValueError('Unsupported source or CSI layout')
    payload = json.loads(row['data'])
    if len(payload) != 256 or any(type(v) is not int or not -128 <= v <= 127 for v in payload):
        raise ValueError('Invalid signed CSI bytes')
    return {'id': int(row['id']), 'device_us': int(row['local_timestamp']), 'rssi': int(row['rssi']),
            'channel': int(row['channel']), 'first_word_invalid': bool(int(row['first_word'])),
            'amplitudes': [math.hypot(payload[2*(64+k % 64)], payload[2*(64+k % 64)+1]) for k in CARRIERS],
            'spectrum': spectrum(payload)}


def packet_error(point):
    """Return a reason, not an exception, for malformed live/replay input."""
    try:
        if not isinstance(point, dict):
            return 'packet is not an object'
        for key in ('t', 'rssi', 'device_unwrapped_us'):
            if isinstance(point[key], bool) or not math.isfinite(point[key]):
                return 'non-finite timing/RSSI'
        if type(point['id']) is not int or point['id'] < 0:
            return 'invalid packet counter'
        if type(point['channel']) is not int or not 1 <= point['channel'] <= 14:
            return 'invalid channel'
        if len(point['spectrum']) != 56 or any(
                isinstance(v, bool) or not math.isfinite(v) or v < 0 for v in point['spectrum']):
            return 'invalid spectrum'
    except (KeyError, TypeError, ValueError, OverflowError):
        return 'missing or malformed packet fields'
    return None
