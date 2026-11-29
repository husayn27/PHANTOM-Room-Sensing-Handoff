"""Passive LD2410 normal reports, separate from LD2450 coordinate reports.

Hi-Link serial protocol normal-report example:
F4 F3 F2 F1 0D 00 02 AA 02 51 00 00 00 00 3B 00 00 55 00 F8 F7 F6 F5.
No configuration commands, physical person count, speed, or device time inferred.
Engineering/command packets are retained by the caller's raw log, not decoded here.
"""
import struct

HEADER = bytes.fromhex("f4f3f2f1")
TAIL = bytes.fromhex("f8f7f6f5")
BAUD = 256000


def decode_frame(frame):
    if (len(frame) != 23 or frame[:4] != HEADER or frame[4:8] != b"\x0d\x00\x02\xaa"
            or frame[17:19] != b"\x55\x00" or frame[19:] != TAIL):
        raise ValueError("Unsupported/corrupt LD2410 normal report")
    target, moving_cm, moving_energy, stationary_cm, stationary_energy, detection_cm = struct.unpack(
        "<BHBHBH", frame[8:17])
    if target > 3 or moving_energy > 100 or stationary_energy > 100:
        raise ValueError("Invalid target state or reported energy percentage")
    return dict(reported_target_state=target,
                reported_state=("NONE", "MOVING", "STATIONARY", "MOVING_AND_STATIONARY")[target],
                reported_presence=target != 0, moving_target=bool(target & 1),
                stationary_target=bool(target & 2), moving_distance_cm=moving_cm,
                stationary_distance_cm=stationary_cm, detection_distance_cm=detection_cm,
                moving_energy=moving_energy, stationary_energy=stationary_energy,
                energy_unit="manufacturer_relative_0_to_100", physical_count=None)


class LD2410Parser:
    def __init__(self):
        self.buffer = bytearray()
        self.discarded_bytes = self.bad_frames = self.unsupported_frames = 0

    def feed(self, chunk):
        if not isinstance(chunk, (bytes, bytearray)) or len(chunk) > 4096:
            raise ValueError("Bounded binary chunks required")
        self.buffer.extend(chunk)
        reports = []
        while True:
            at = self.buffer.find(HEADER)
            if at < 0:
                drop = max(0, len(self.buffer)-3)
                self.discarded_bytes += drop
                del self.buffer[:drop]
                break
            if at:
                self.discarded_bytes += at
                del self.buffer[:at]
            if len(self.buffer) < 6:
                break
            length = int.from_bytes(self.buffer[4:6], "little")
            if not 13 <= length <= 128:
                self.bad_frames += 1
                self.discarded_bytes += 1
                del self.buffer[0]
                continue
            size = length+10
            if len(self.buffer) < size:
                break
            frame = bytes(self.buffer[:size])
            if frame[-4:] != TAIL:
                self.bad_frames += 1
                self.discarded_bytes += 1
                del self.buffer[0]
                continue
            del self.buffer[:size]
            if length != 13 or frame[6] != 2:
                self.unsupported_frames += 1
                continue
            try:
                reports.append((frame, decode_frame(frame)))
            except ValueError:
                self.bad_frames += 1
        return reports
