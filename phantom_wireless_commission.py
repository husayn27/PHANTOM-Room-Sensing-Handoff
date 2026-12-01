"""Commission variant fed by phantom_wireless UDP datagrams instead of serial.

WirelessCommission reuses Commission's journals, hash chain, session.json,
decoders, and per-line routing (Commission.route_line) unchanged; only the
byte source differs. Each decoded PHW1 datagram is journaled as a
``wireless_receipt`` event (analogous to ``raw_receipt``) and its line
records are routed exactly as serial lines. Duplicates are dropped by
phantom_wireless.Receiver before they reach us, so they never double-journal
data events; they are counted in receiver stats only. Sequence gaps observed
in receiver stats are journaled as health events.

Stale detection reuses Commission.status_now (last routed receipt). A clock
offset estimate (host ns <-> node device us, see phantom_wireless.ClockOffset)
is maintained per datagram and exposed in state().

Stdlib only; Raspberry Pi 5 compatible.
"""
import threading
import time

from phantom_commission import Commission
from phantom_wireless import Receiver, ClockOffset, key_from_env


class WirelessCommission(Commission):
    def __init__(self, root, bind, port, key=None, clock=time.monotonic_ns, **kwargs):
        self.bind = bind
        self.port = int(port)
        # Fail closed: no key, no commission. The error message names the env var.
        self.key = key if key is not None else key_from_env()
        self.clock_offset = ClockOffset()
        self.receiver = None
        self._last_receiver_stats = {}
        self._gaps_journaled = 0
        self._fatal = None
        # The wireless Receiver stamps receipts with time.monotonic_ns(); use
        # the same monotonic domain (serial Commission parity) so status_now()
        # staleness arithmetic is valid and journals match the Studio tailer.
        super().__init__(root, f"udp:{bind}:{int(port)}", clock=clock,
                         transport="udp", **kwargs)

    def new_segment(self, reason):
        self._fatal = None
        self._gaps_journaled = 0
        super().new_segment(reason)

    def _on_datagram(self, host_ns, node_mac, payload_seq, device_us, lines):
        """phantom_wireless.Receiver callback; runs on the receiver thread."""
        if self.done.is_set():
            return
        try:
            with self.lock:
                stats = self.receiver.stats_snapshot().get(node_mac, {}) \
                    if self.receiver else {}
                self.clock_offset.update(host_ns, device_us)
                self.event("wireless_receipt", dict(
                    epoch=self.epoch, host_ns=host_ns, node_mac=node_mac,
                    payload_seq=payload_seq, device_us=device_us,
                    record_count=len(lines), bytes=stats.get("last_bytes")))
                gaps = stats.get("sequence_gaps") or 0
                if gaps > self._gaps_journaled:
                    self.event("health", dict(
                        epoch=self.epoch, host_ns=host_ns,
                        kind="wireless_sequence_gap", node_mac=node_mac,
                        new_gaps=gaps-self._gaps_journaled, total_gaps=gaps))
                    self._gaps_journaled = gaps
            for line in lines:
                self.route_line(line.encode("utf-8"), host_ns)
        except OSError as exc:
            # Fatal per-line condition (e.g. PHANTOM_CSI_DROP, UART fault,
            # nonmonotonic bridge data). Mirror serial semantics: surface it on
            # the reader loop so run_reader opens a new segment; never let it
            # kill the receiver thread silently.
            self._fatal = exc

    def receive(self):
        receiver = None
        try:
            receiver = Receiver(self.key, self._on_datagram,
                                bind=self.bind, port=self.port)
            with self.lock:
                self.receiver = receiver
                self._gaps_journaled = 0
            receiver.start()
            with self.lock:
                self.port = receiver.port
                self.serial_port = f"udp:{self.bind}:{receiver.port}"
                self.connected = True
                self.event("connection", dict(epoch=self.epoch, state="connected",
                                              host_ns=self.clock()))
            while not self.done.wait(.1):
                if self._fatal is not None:
                    raise self._fatal
                thread = getattr(receiver, "_thread", None)
                if thread is not None and not thread.is_alive():
                    raise OSError("Wireless receiver stopped; reopen in new segment")
                self.update_status()
        except Exception as exc:
            with self.lock:
                self.last_error = str(exc)
                self.recovery_blocked = any(s in str(exc) for s in
                    ("identity mismatch", "header mismatch"))
                self.event("fault", dict(epoch=self.epoch, host_ns=self.clock(),
                                         reason=str(exc)))
        finally:
            if receiver:
                with self.lock:
                    self._last_receiver_stats = receiver.stats_snapshot()
                receiver.stop()
            with self.lock:
                self.receiver = None
                self.connected = False
                self.event("connection", dict(epoch=self.epoch, state="disconnected",
                                              host_ns=self.clock()))
                self.update_status()

    def state(self):
        result = super().state()
        with self.lock:
            result["wireless"] = dict(
                bind=self.bind, port=self.port,
                receiver=(self.receiver.stats_snapshot() if self.receiver
                          else dict(self._last_receiver_stats)),
                clock_offset=self.clock_offset.state())
        return result
