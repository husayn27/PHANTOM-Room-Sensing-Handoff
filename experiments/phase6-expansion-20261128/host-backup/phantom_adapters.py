"""Explicit telemetry adapters and bounded asynchronous intake, no port I/O."""
import json
from queue import Full, Queue
import threading

from csi_packet import packet_error
from phantom_recording import encode, validate_packet


def canonical_csi(decoded, config, sensor_id):
    """Bridge the verified legacy decoder, retaining RX identity and host clock.

    Caller must establish config.clock_domain for this acquisition. Never substitute
    the transmitted source MAC for the receiving board identity.
    """
    sensor = next((s for s in config["sensors"] if s["id"] == sensor_id), None)
    if sensor is None or sensor["kind"] != "csi" or packet_error(decoded):
        raise ValueError("Invalid decoded CSI or sensor slot")
    if decoded.get("receiver_id") != sensor["identity"] or type(decoded.get("host_monotonic_ns")) is not int:
        raise ValueError("Verified receiver identity and common-host timestamp are required")
    p = dict(sensor=sensor_id, identity=decoded["receiver_id"], sequence=decoded["id"],
             host_ns=decoded["host_monotonic_ns"], device_us=decoded["device_unwrapped_us"],
             clock_domain=config["clock_domain"], values={
                 k: decoded[k] for k in ("spectrum", "channel", "rssi")})
    validate_packet(p, config)
    return p


def canonical_json(line, config):
    """Only the documented canonical JSON schema, not any vendor radar binary."""
    if not isinstance(line, (str, bytes)) or len(line) > 16384:
        raise ValueError("Canonical input line too large or not text")
    p = json.loads(line)
    validate_packet(p, config)
    return p


class QueuedIntake:
    """Bounded queue. Backpressure is explicit and audited; close drains before seal."""
    def __init__(self, recorder, capacity=256):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Positive queue capacity required")
        self.recorder, self.queue = recorder, Queue(maxsize=capacity)
        self.closed, self.error = False, None
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._consume, daemon=True)
        self.thread.start()

    def _consume(self):
        while True:
            p = self.queue.get()
            try:
                if p is None:
                    return
                if self.error is None:
                    self.recorder.ingest(p)
            except Exception as exc:
                self.error = exc  # I/O failure leaves an incomplete journal; never mark complete.
            finally:
                self.queue.task_done()

    def offer(self, packet):
        with self.lock:
            if self.closed or self.error:
                raise ValueError("Intake closed or failed") from self.error
            try:
                p = json.loads(encode(packet))
            except (ValueError, TypeError) as exc:
                self.recorder.reject("Malformed queue input: "+str(exc), packet)
                return False
            if p is None:
                self.recorder.reject("Null queue input", packet)
                return False
            try:
                self.queue.put_nowait(p)
                return True
            except Full:
                self.recorder.reject("Intake queue overflow; packet not accepted", p)
                return False

    def close(self):
        with self.lock:
            if self.closed:
                raise ValueError("Intake already closed")
            self.closed = True
            self.queue.put(None)
        self.thread.join()
        if self.error:
            self.recorder.file.close()
            raise RuntimeError("Intake failed; incomplete recording preserved") from self.error
        return self.recorder.close()
