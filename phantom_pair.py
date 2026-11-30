"""Two independent physical LD2410C streams plus existing CSI RX telemetry."""
import argparse
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import signal

from phantom_commission import Commission, inspect_run
from phantom_recording import write_new, sha
from phantom_studio import handler
from phantom_wireless import WirelessError, key_from_env
from phantom_wireless_commission import WirelessCommission

TX_MAC = "30:76:f5:94:40:f8"
RX_MAC = "e0:8c:fe:e6:79:d0"


def parse_source(source):
    """Parse 'serial:<port>' or 'udp:<bind_ip>:<port>' into an endpoint dict."""
    parts = source.split(":")
    if parts[0] == "serial" and len(parts) == 2 and parts[1]:
        return dict(transport="serial", port=parts[1])
    if parts[0] == "udp" and len(parts) == 3 and parts[1] and parts[2].isdigit():
        return dict(transport="udp", bind=parts[1], port=int(parts[2]))
    raise ValueError(f"Invalid source {source!r}; expected serial:<port> or udp:<bind_ip>:<port>")


def resolve_endpoint(source, port):
    """Backward-compatible source selection: --tx-source/--rx-source win over ports."""
    if source is not None:
        return parse_source(source)
    if port is None:
        raise ValueError("A serial port or an explicit source is required")
    return dict(transport="serial", port=port)


class Pair:
    def __init__(self, root, tx_port=None, rx_port=None, factory=None, peripherals_wired=False, rx_baud=115200,
                 rx_cohort=None, tx_cohort=None, tx_source=None, rx_source=None):
        tx = resolve_endpoint(tx_source, tx_port)
        rx = resolve_endpoint(rx_source, rx_port)
        identity = lambda e: (e["transport"], str(Path(e["port"]).resolve()) if e["transport"] == "serial"
                              else (e["bind"], e["port"]))
        if identity(tx) == identity(rx):
            raise ValueError("Independent serial ports required")
        # Fail closed before any output exists: UDP sources need the pre-shared key.
        key = key_from_env() if "udp" in (tx["transport"], rx["transport"]) else None
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=False)
        self.closed = False
        self.peripherals_wired = peripherals_wired
        domain = secrets.token_hex(16)
        self.streams = {}

        def build(sensor_root, endpoint, **kwargs):
            if endpoint["transport"] == "udp":
                return WirelessCommission(sensor_root, endpoint["bind"], endpoint["port"],
                                          key=key, **kwargs)
            return Commission(sensor_root, endpoint["port"], factory, **kwargs)

        try:
            self.streams["radar1"] = build(self.root/"radar1", tx,
                                           expected_mac=TX_MAC, clock_domain=domain,
                                           auto_reconnect=True,
                                           **(dict(cohort=tx_cohort) if tx_cohort else {}))
            self.streams["radar2"] = build(self.root/"radar2", rx,
                                           expected_mac=RX_MAC, sensor_id="radar2",
                                           csi_enabled=True,
                                           cohort=rx_cohort or (f"rx-csi-rate-study-{rx_baud}" if rx_baud != 115200 else
                                                   "rx-fixed-scale-aux-v1" if peripherals_wired else "rx-fixed-scale-radar-v1"),
                                           clock_domain=domain, peripherals_enabled=peripherals_wired,
                                           auto_reconnect=True, host_baud=rx_baud)
            write_new(self.root/"session.json", dict(
                schema="phantom-radar-pair-v1", mode="LIVE", clock_domain=domain,
                boards=[dict(sensor=s, mac=c.expected_mac, port=c.serial_port, transport=c.transport)
                        for s, c in self.streams.items()],
                unavailable=[] if peripherals_wired else ["accelerometer1", "light1"],
                peripherals_wiring_operator_confirmed=peripherals_wired,
                physical_sync_verified=False, model=None, training_ready=False))
        except Exception:
            for stream in self.streams.values():
                stream.close()
            raise

    def connect(self):
        for stream in self.streams.values():
            stream.connect()

    def state(self):
        states = {sid: c.state() for sid, c in self.streams.items()}
        return dict(mode="LIVE", schema="phantom-radar-pair-v1", radars=states,
                    csi=states["radar2"]["csi"], prediction="UNKNOWN", confidence=None,
                    peripherals=states["radar2"]["peripherals"],
                    sealed=self.closed, root=str(self.root.resolve()),
                    unavailable={} if self.peripherals_wired else
                    dict(accelerometer1="Not commissioned", light1="Not commissioned"))

    def action(self, action, body):
        if self.closed:
            raise ValueError("Pair recording is sealed")
        if action == "reconnect":
            sensor = body.get("sensor")
            if sensor not in self.streams:
                raise ValueError("Explicit radar1 or radar2 required")
            self.streams[sensor].connect()
        elif action == "stop":
            self.close()
        else:
            raise ValueError("Unsupported pair action")
        return self.state()

    def close(self):
        if self.closed:
            return
        for stream in self.streams.values():
            stream.close()
        self.closed = True
        write_new(self.root/"manifest.json", dict(
            schema="phantom-radar-pair-v1", session_sha256=sha(self.root/"session.json"),
            children={sid: sha(c.root/"manifest.json") for sid, c in self.streams.items()},
            training_ready=False))


def inspect_pair(root):
    root = Path(root)
    m = json.loads((root/"manifest.json").read_text())
    if m["schema"] != "phantom-radar-pair-v1" or set(m["children"]) != {"radar1", "radar2"}:
        raise ValueError("Invalid pair manifest")
    if sha(root/"session.json") != m["session_sha256"]:
        raise ValueError("Pair configuration changed")
    results = {}
    for sensor, digest in m["children"].items():
        if sha(root/sensor/"manifest.json") != digest:
            raise ValueError("Child manifest changed")
        results[sensor] = inspect_run(root/sensor)
    return dict(verified=True, streams=results, training_ready=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("root", type=Path)
    serve.add_argument("--tx-port")
    serve.add_argument("--rx-port")
    serve.add_argument("--tx-source", help="serial:<port> or udp:<bind_ip>:<port>; overrides --tx-port")
    serve.add_argument("--rx-source", help="serial:<port> or udp:<bind_ip>:<port>; overrides --rx-port")
    serve.add_argument("--http-port", type=int, default=8772)
    serve.add_argument("--rx-baud", type=int, default=115200, help="Explicit receiver console baud for separate acquisition studies")
    serve.add_argument("--rx-cohort", help="Explicit receiver firmware cohort label (e.g. compact CSI encoding)")
    serve.add_argument("--tx-cohort", help="Explicit transmitter firmware cohort label (e.g. CSI packet rate)")
    serve.add_argument("--allow-hardware-open", action="store_true")
    serve.add_argument("--peripherals-wired", action="store_true",
                       help="Operator confirmed second-board ADXL345/TEMT6000 wiring; ADC cannot detect disconnection")
    check = sub.add_parser("inspect")
    check.add_argument("root", type=Path)
    args = p.parse_args()
    if args.command == "inspect":
        print(json.dumps(inspect_pair(args.root), indent=2))
        return
    if not args.allow_hardware_open:
        p.error("--allow-hardware-open is required")
    try:
        app = Pair(args.root, args.tx_port, args.rx_port, peripherals_wired=args.peripherals_wired, rx_baud=args.rx_baud,
                   rx_cohort=args.rx_cohort, tx_cohort=args.tx_cohort,
                   tx_source=args.tx_source, rx_source=args.rx_source)
    except (ValueError, WirelessError) as exc:
        p.error(str(exc))
    server = None
    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.http_port),
                                     handler(app, secrets.token_hex(24),
                                             Path(__file__).with_name("phantom_pair.html")))
        server.daemon_threads = True
        app.connect()
        print(f"PHANTOM LIVE radar pair http://127.0.0.1:{args.http_port}", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if server:
            server.server_close()
        app.close()


if __name__ == "__main__":
    main()
