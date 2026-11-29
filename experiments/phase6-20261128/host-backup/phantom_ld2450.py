"""Passive HLK-LD2450 periodic target reports, NOT LD2410/LD2451.

Layout/sign conventions follow indexed Hi-Link reporting documentation and
its worked example. This is not verification against an actual module revision.
See PHASE5_HARDWARE_AND_FIRST_DAY.md for sources and limitations.
No configuration commands, persistent target IDs, CRC, sequence counter,
device timestamp, or physical person-count inference are invented here.
"""
import math
import struct

HEADER = b"\xaa\xff\x03\x00"
TAIL = b"\x55\xcc"
FRAME_BYTES = 30
BAUD = 256000


def signed_coordinate(word):
    """Bit 15 set means positive magnitude; this is NOT two's complement."""
    magnitude = word & 0x7fff
    return magnitude if word & 0x8000 else -magnitude


def decode_frame(frame):
    if len(frame) != FRAME_BYTES or frame[:4] != HEADER or frame[-2:] != TAIL:
        raise ValueError("Invalid LD2450 periodic report framing")
    targets = []
    for slot in range(3):
        raw = frame[4+slot*8:12+slot*8]
        x, y, speed, resolution = struct.unpack("<HHHH", raw)
        # All-zero target blocks are the documented absent-target representation.
        if raw == bytes(8):
            continue
        x, y, speed = map(signed_coordinate, (x, y, speed))
        targets.append(dict(slot=slot+1, x_mm=x, y_mm=y, speed_cm_s=speed,
                            resolution_mm=resolution, distance_m=math.hypot(x, y)/1000))
    return dict(presence=bool(targets),
                motion=max((abs(t["speed_cm_s"])/100 for t in targets), default=0.),
                distance_m=min((t["distance_m"] for t in targets), default=0.),
                targets=targets, reported_targets=len(targets),
                motion_unit="m/s", presence_semantics="reported_target_not_verified_human",
                physical_count=None)


class LD2450Parser:
    """Bounded resynchronizing stream parser; preserves each accepted raw frame."""
    def __init__(self):
        self.buffer = bytearray()
        self.discarded_bytes = 0
        self.bad_frames = 0

    def feed(self, chunk):
        if not isinstance(chunk, bytes) or len(chunk) > 4096:
            raise ValueError("Expected a bounded serial byte chunk")
        self.buffer.extend(chunk)
        frames = []
        while len(self.buffer) >= 4:
            index = self.buffer.find(HEADER)
            if index < 0:
                self.discarded_bytes += len(self.buffer)-3
                del self.buffer[:-3]
                break
            if index:
                self.discarded_bytes += index
                del self.buffer[:index]
            if len(self.buffer) < FRAME_BYTES:
                break
            frame = bytes(self.buffer[:FRAME_BYTES])
            if frame[-2:] != TAIL:
                self.bad_frames += 1
                self.discarded_bytes += 1
                del self.buffer[0]
                continue
            del self.buffer[:FRAME_BYTES]
            frames.append((frame, decode_frame(frame)))
        return frames
