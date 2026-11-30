"""Simulated-node end-to-end validation: replay a recorded acquisition over
the PHW1 UDP wireless protocol into a WirelessCommission and prove the
replayed journal reproduces the original serial-acquired journal exactly.

This is the pre-firmware proof that the wireless data plane is lossless and
semantics-preserving: the bytes the firmware once emitted over UART (stored
verbatim in a node directory's ``serial.bin``) are split back into lines,
batched into PHW1 datagrams (phantom_wireless.sender, ~1200-byte batches,
synthetic monotonic device_us), streamed over 127.0.0.1 into a fresh
WirelessCommission, and the resulting journal is compared event-by-event
against the source journal.

Comparison is semantic, not literal: for the data-event kinds
(``csi_packet``, ``packet``, ``peripheral_packet``) the counts, order, and
semantic fields must match; host-timing fields (host_ns, epoch,
host_frame_sequence) and hash-chain fields are ignored by definition. The
verdict also requires zero sequence gaps, duplicates, bad tags, and bad
formats in the receiver stats.

CLI:
    PHANTOM_SENSOR_KEY=<hex> python3 phantom_wireless_replay.py \
        <source_node_dir> <target_root>

Prints the JSON verdict; exit status 0 on PASS, 1 on FAIL, 2 on error.
Stdlib only; Raspberry Pi 5 compatible.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from phantom_recording import ZERO
from phantom_wireless import HEADER_SIZE, MAX_DATAGRAM, TAG_SIZE, sender
from phantom_wireless_commission import WirelessCommission

# Semantic fields compared per data-event kind. Everything else (host_ns,
# epoch, host_frame_sequence, identity, timing prose, hash-chain fields) is
# transport/host metadata and is ignored by design.
SEMANTIC_FIELDS = {
    "csi_packet": ("sequence", "values", "raw_hex"),
    "packet": ("sensor", "raw_hex", "values"),
    "peripheral_packet": ("sequence", "values"),
}
DATA_KINDS = tuple(SEMANTIC_FIELDS)

PAYLOAD_BUDGET = MAX_DATAGRAM - HEADER_SIZE - TAG_SIZE


def _wait_for(predicate, timeout, interval=0.005):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


def load_source_config(source_dir):
    """Derive commission configuration from the recorded session.json.

    sensor_id defaults to the node directory name (e.g. ``radar2``);
    csi/peripheral enablement mirrors the recorded available_profile.
    """
    source_dir = Path(source_dir)
    session = json.loads((source_dir / "session.json").read_text())
    profile = session.get("available_profile") or []
    hardware = session.get("hardware") or {}
    expected_mac = hardware.get("bridge_mac")
    if not expected_mac:
        raise ValueError("source session.json has no hardware.bridge_mac")
    sensor_id = source_dir.name
    if sensor_id not in profile:
        # Fall back to the first non-CSI profile entry.
        sensor_id = next((s for s in profile if s != "csi1"
                          and not s.startswith(("accelerometer", "light"))),
                         source_dir.name)
    peripherals = {"accelerometer1", "light1"}
    return dict(expected_mac=expected_mac,
                sensor_id=sensor_id,
                csi_enabled="csi1" in profile,
                peripherals_enabled=any(p in profile for p in peripherals))


def iter_serial_lines(serial_bin):
    """Yield the exact line records the serial commission routed.

    Splits on ``\\n`` only (a trailing ``\\r`` stays, exactly as the serial
    reader's partition left it), decodes UTF-8, and drops empty records
    (they route to nothing and cannot survive a single-empty-line datagram).
    """
    with Path(serial_bin).open("rb") as f:
        for raw in f:
            if raw.endswith(b"\n"):
                raw = raw[:-1]
            if not raw:
                continue
            yield raw.decode("utf-8")


def make_batches(lines, batch_bytes=1200, max_records=255):
    """Group line records into PHW1-legal batches (~batch_bytes payload)."""
    budget = min(batch_bytes, PAYLOAD_BUDGET - 8)
    batch, size = [], 0
    for line in lines:
        n = len(line.encode("utf-8"))
        if n > PAYLOAD_BUDGET:
            raise ValueError(f"single line exceeds PHW1 datagram: {n} bytes")
        # size = bytes of the newline-joined payload for the pending batch
        added = n if not batch else 1 + n
        if batch and (size + added > budget or len(batch) >= max_records):
            yield batch
            batch, size = [], 0
            added = n
        batch.append(line)
        size += added
    if batch:
        yield batch


def replay(source_dir, target_root, key, node_mac=None, batch_bytes=1200,
           rate_hz=0.0, window=16, drain_timeout=300.0, verbose=False):
    """Stream source_dir/serial.bin into a fresh WirelessCommission.

    ``rate_hz`` > 0 caps datagrams per second; 0 means max speed with
    flow-control windows: after every ``window`` datagrams the sender waits
    until the receiver stats confirm arrival, so loopback socket buffers can
    never overflow. Returns a run-info dict (commission state included).
    """
    source_dir = Path(source_dir)
    config = load_source_config(source_dir)
    node_mac = node_mac or config["expected_mac"]
    lines = list(iter_serial_lines(source_dir / "serial.bin"))
    batches = list(make_batches(lines, batch_bytes))

    commission = WirelessCommission(
        target_root, "127.0.0.1", 0, key=key,
        expected_mac=config["expected_mac"], sensor_id=config["sensor_id"],
        csi_enabled=config["csi_enabled"],
        peripherals_enabled=config["peripherals_enabled"])
    commission.connect()
    try:
        if not _wait_for(lambda: commission.receiver is not None, 10):
            raise TimeoutError("wireless receiver did not bind")
        port = commission.receiver.port
        send = sender(key, ("127.0.0.1", port), node_mac)
        sent = 0
        started = time.monotonic()
        try:
            for batch in batches:
                send(sent * 1000, batch)  # synthetic monotonic device_us
                sent += 1
                if rate_hz > 0:
                    target_elapsed = sent / rate_hz
                    lag = started + target_elapsed - time.monotonic()
                    if lag > 0:
                        time.sleep(lag)
                if sent % window == 0:
                    if not _wait_for(lambda: _received(commission) >= sent,
                                     drain_timeout):
                        _check_worker(commission)
                        raise TimeoutError(
                            f"receiver stalled at {_received(commission)}/{sent} datagrams")
                    _check_worker(commission)
                if verbose and sent % 1000 == 0:
                    print(f"  sent {sent}/{len(batches)} datagrams", file=sys.stderr)
        finally:
            send.close()
        # Drain: all datagrams received, then all lines routed and journaled.
        if not _wait_for(lambda: _received(commission) >= sent, drain_timeout):
            raise TimeoutError(
                f"drain failed: {_received(commission)}/{sent} datagrams received")
        _check_worker(commission)
        routed = lambda: (commission.frames + commission.csi_frames
                          + commission.peripherals.samples + commission.rejected)
        previous, stable = -1, 0
        deadline = time.monotonic() + drain_timeout
        while time.monotonic() < deadline and stable < 3:
            current = routed()
            stable = stable + 1 if current == previous else 0
            previous = current
            if stable < 3:
                time.sleep(0.05)
        _check_worker(commission)
    finally:
        commission.close()
    duration = time.monotonic() - started
    state = commission.state()
    return dict(source=str(source_dir), target=str(target_root),
                lines=len(lines), datagrams=sent, duration_s=round(duration, 3),
                receiver=state["wireless"]["receiver"],
                frames=commission.frames, csi_frames=commission.csi_frames,
                peripheral_samples=commission.peripherals.samples,
                rejected=commission.rejected, last_error=commission.last_error)


def _received(commission):
    rx = commission.receiver
    snap = rx.stats_snapshot() if rx is not None else commission._last_receiver_stats
    return sum(st.get("received", 0) for st in snap.values())


def _check_worker(commission):
    if commission.worker is not None and not commission.worker.is_alive() \
            and commission.last_error:
        raise RuntimeError(f"commission reader died: {commission.last_error}")


# --- journal comparison -------------------------------------------------------

def _stream_events(path, verify=True):
    """Streaming hash-chain-verified journal reader (never loads 400 MB)."""
    previous = ZERO
    with Path(path).open() as f:
        for index, line in enumerate(f):
            if not line.endswith("\n"):
                raise ValueError(f"truncated journal: {path}")
            entry = json.loads(line)
            digest = entry.pop("sha256", None)
            if verify:
                from phantom_recording import encode as _encode
                if (entry.get("index") != index or entry.get("previous") != previous
                        or hashlib.sha256(_encode(entry).encode()).hexdigest() != digest):
                    raise ValueError(f"journal hash/index mismatch at {index} in {path}")
            previous = digest
            yield entry["kind"], entry["payload"]


def _data_events(path, kinds=DATA_KINDS, receipt_kind="wireless_receipt"):
    events = {k: [] for k in kinds}
    receipts = 0
    for kind, payload in _stream_events(path):
        if kind in events:
            events[kind].append(payload)
        elif kind == receipt_kind:
            receipts += 1
    return events, receipts


def compare(source_dir, target_root, run_info=None, max_mismatches=10):
    """Semantic data-event comparison between source and replayed journals."""
    source_events, _ = _data_events(Path(source_dir) / "events.jsonl")
    replayed_events, receipts = _data_events(Path(target_root) / "events.jsonl")

    mismatches = []
    per_kind = {}
    for kind in DATA_KINDS:
        src, rep = source_events[kind], replayed_events[kind]
        count = min(len(src), len(rep))
        kind_mismatch = 0
        for i in range(count):
            for field in SEMANTIC_FIELDS[kind]:
                if src[i].get(field) != rep[i].get(field):
                    kind_mismatch += 1
                    if len(mismatches) < max_mismatches:
                        mismatches.append(dict(
                            kind=kind, index=i, field=field,
                            source=src[i].get(field), replayed=rep[i].get(field)))
                    break
        if len(src) != len(rep):
            kind_mismatch += abs(len(src) - len(rep))
            if len(mismatches) < max_mismatches:
                mismatches.append(dict(
                    kind=kind, index=count, field="__count__",
                    reason=f"source has {len(src)}, replayed has {len(rep)}"))
        per_kind[kind] = dict(source=len(src), replayed=len(rep),
                              mismatches=kind_mismatch,
                              match=len(src) == len(rep) and kind_mismatch == 0)

    receiver = (run_info or {}).get("receiver", {})
    receiver_totals = dict(
        received=sum(st.get("received", 0) for st in receiver.values()),
        sequence_gaps=sum(st.get("sequence_gaps", 0) for st in receiver.values()),
        duplicates=sum(st.get("duplicates", 0) for st in receiver.values()),
        bad_tag=sum(st.get("bad_tag", 0) for st in receiver.values()),
        bad_format=sum(st.get("bad_format", 0) for st in receiver.values()))
    clean_transport = (receiver_totals["sequence_gaps"] == 0
                       and receiver_totals["duplicates"] == 0
                       and receiver_totals["bad_tag"] == 0
                       and receiver_totals["bad_format"] == 0)
    journals_match = all(k["match"] for k in per_kind.values())
    verdict = dict(
        PASS=journals_match and clean_transport,
        source=str(source_dir), target=str(target_root),
        kinds=per_kind, mismatches=mismatches,
        wireless_receipts=receipts,
        receiver_stats=receiver_totals,
        receiver_stats_per_node=receiver)
    if run_info:
        verdict["run"] = {k: run_info[k] for k in
                          ("lines", "datagrams", "duration_s", "frames",
                           "csi_frames", "peripheral_samples", "rejected",
                           "last_error")}
    return verdict


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Replay a recorded serial acquisition over PHW1 UDP into a "
                    "WirelessCommission and verify journal equivalence.")
    ap.add_argument("source_node_dir")
    ap.add_argument("target_root")
    ap.add_argument("--node-mac", default=None,
                    help="sender node MAC (default: source bridge MAC)")
    ap.add_argument("--batch-bytes", type=int, default=1200)
    ap.add_argument("--rate-hz", type=float, default=0.0,
                    help="datagrams per second cap (0 = max speed, flow-controlled)")
    ap.add_argument("--drain-timeout", type=float, default=300.0)
    ap.add_argument("--max-mismatches", type=int, default=10)
    ap.add_argument("--compare-only", action="store_true",
                    help="skip replay; compare an existing target_root journal")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    from phantom_wireless import key_from_env
    run_info = None
    try:
        if not args.compare_only:
            key = key_from_env()
            run_info = replay(args.source_node_dir, args.target_root, key,
                              node_mac=args.node_mac,
                              batch_bytes=args.batch_bytes,
                              rate_hz=args.rate_hz,
                              drain_timeout=args.drain_timeout,
                              verbose=args.verbose)
        verdict = compare(args.source_node_dir, args.target_root,
                          run_info=run_info, max_mismatches=args.max_mismatches)
    except Exception as exc:
        print(json.dumps(dict(PASS=False, error=str(exc)), indent=2))
        return 2
    print(json.dumps(verdict, indent=2))
    return 0 if verdict["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
