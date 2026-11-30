"""Shared signed-I/Q decoder and finite packet checks, stdlib only."""
import base64
import binascii
import json
import math
import zlib

from csi_metrics import spectrum

CARRIERS = (-20, -10, 10, 20)
TX = '1a:00:00:00:00:00'
COMPACT_HEADER = ('type_b64,id,rssi,rate,sig_mode,mcs,bandwidth,stbc,noise_floor,channel,'
                  'secondary_channel,local_timestamp,len,first_word,crc32,data_b64').split(',')


def compact_row(text):
    """Map a CRC-checked CSI_B64 line onto the canonical CSV row used by decode().

    The receiver firmware only emits CSI from TX, so the transmitter MAC is implied;
    fields absent from the compact format are those decode() never reads.
    """
    text = text.strip()
    fields = text.split(',')
    if fields[0] != 'CSI_B64' or len(fields) != len(COMPACT_HEADER):
        raise ValueError('CSI compact column mismatch')
    c = dict(zip(COMPACT_HEADER[1:], fields[1:]))
    try:
        payload = base64.b64decode(c['data_b64'], validate=True)
    except binascii.Error as exc:
        raise ValueError('CSI compact payload is not base64') from exc
    head = text[:text.rindex(',', 0, text.rindex(','))+1].encode()
    if len(payload) != int(c['len']) or zlib.crc32(payload, zlib.crc32(head)) != int(c['crc32'], 16):
        raise ValueError('CSI compact payload failed CRC/length check')
    values = [b - 256 if b > 127 else b for b in payload]
    return dict(type='CSI_DATA', id=c['id'], mac=TX, rssi=c['rssi'], rate=c['rate'],
                sig_mode=c['sig_mode'], mcs=c['mcs'], bandwidth=c['bandwidth'], smoothing='',
                not_sounding='', aggregation='', stbc=c['stbc'], fec_coding='', sgi='',
                noise_floor=c['noise_floor'], ampdu_cnt='', channel=c['channel'],
                secondary_channel=c['secondary_channel'], local_timestamp=c['local_timestamp'],
                ant='', sig_len='', rx_format='', len=c['len'], first_word=c['first_word'],
                data=json.dumps(values, separators=(',', ':')))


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
