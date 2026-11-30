"""Phase 7 Studio nodes UI: distributed sensor-node status block tests.

Covers the EXPERIMENTAL `nodes` / `links` state additions and the optional
room_layout.json config surfacing. All synthetic; no hardware, no ports.
"""
import json
import time
from pathlib import Path

import pytest

import phantom_app as PA
from phantom_recording import ZERO, append_entry, encode

MAC1 = "30:76:f5:94:40:f8"
MAC2 = "e0:8c:fe:e6:79:d0"


def write_journal(path, events):
    idx, previous = 0, ZERO
    with path.open("x") as f:
        for kind, payload in events:
            previous = append_entry(f, idx, previous, kind, payload)
            idx += 1


def build_acquisition(root, transport="udp", wireless=True):
    """Minimal phantom-radar-pair-v1 acquisition with radar1/radar2 journals."""
    root = Path(root)
    (root/"radar1").mkdir(parents=True)
    (root/"radar2").mkdir(parents=True)
    boards = [dict(sensor="radar1", mac=MAC1, port="/dev/ttyTEST0"),
              dict(sensor="radar2", mac=MAC2, port="/dev/ttyTEST1")]
    if transport is not None:
        for b in boards:
            b["transport"] = transport
    (root/"session.json").write_text(json.dumps(dict(
        schema="phantom-radar-pair-v1", mode="LIVE", clock_domain="0" * 32,
        boards=boards, unavailable=["accelerometer1", "light1"],
        peripherals_wiring_operator_confirmed=True,
        physical_sync_verified=False, model=None, training_ready=False)))
    now = time.monotonic_ns()

    r1 = []
    # 40 radar packets at 1 Hz spacing over the trailing 40 s
    for i in range(40):
        t = now-(39-i)*1_000_000_000
        r1.append(("packet", dict(epoch=1, host_ns=t, sensor="radar1", values=None)))
    r1.append(("health", dict(epoch=1, status="AVAILABLE", host_ns=now-500_000_000)))
    if wireless:
        # 12 datagrams over the trailing 60 s, payload_seq 1..13 missing 7,
        # node clock 40 ms behind the host clock, 128-byte datagrams
        seqs = [s for s in range(1, 14) if s != 7]
        for i, s in enumerate(seqs):
            t = now-(11-i)*5_000_000_000
            r1.append(("wireless_receipt", dict(
                epoch=1, host_ns=t, node_mac=MAC1, payload_seq=s,
                device_us=t//1000-40_000, record_count=4, bytes=128)))
        r1.append(("node_health", dict(
            epoch=1, host_ns=now-2_000_000_000, sequence=9, device_us=now//1000-40_000,
            uptime_s=3600, heap_free=151_000, heap_min=140_000, rssi=-55,
            association_uptime_s=3_500, telemetry_drops=2, csi_drops=1, uart_faults=0)))
    write_journal(root/"radar1"/"events.jsonl", r1)

    r2 = []
    for i in range(30):
        t = now-(29-i)*2_000_000_000
        r2.append(("packet", dict(epoch=1, host_ns=t, sensor="radar2", values=None)))
    # CSI packets: sequences 1..31 with 16 missing -> one discontinuity, span 30
    for i, s in enumerate([q for q in range(1, 32) if q != 16]):
        t = now-(29-i)*2_000_000_000
        r2.append(("csi_packet", dict(epoch=1, host_ns=t, sensor="csi1", sequence=s)))
    r2.append(("health", dict(epoch=1, status="AVAILABLE", host_ns=now-400_000_000)))
    if wireless:
        r2.append(("node_health", dict(
            epoch=1, host_ns=now-1_000_000_000, sequence=4, device_us=now//1000-40_000,
            uptime_s=3600, heap_free=98_000, heap_min=90_000, rssi=-61,
            association_uptime_s=3_400, telemetry_drops=0, csi_drops=3, uart_faults=0)))
    write_journal(root/"radar2"/"events.jsonl", r2)
    return root


@pytest.fixture(scope="module")
def live_app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("nodes-acq")
    source = build_acquisition(tmp/"acquisition", transport="udp", wireless=True)
    data = tmp/"studio-data"
    data.mkdir()
    app = PA.create_app(source=source, mode="LIVE", data=data)
    yield app
    app.close()


def test_nodes_block_present_and_correct(live_app):
    st = live_app.state()
    nodes = {n["id"]: n for n in st["nodes"]}
    assert set(nodes) == {"radar1", "radar2"}

    n1 = nodes["radar1"]
    assert n1["mac"] == MAC1
    assert n1["transport"] == "udp"
    assert n1["status"] == "AVAILABLE"
    assert n1["rates_hz"]["radar"] == pytest.approx(40/60, rel=0.05)
    assert n1["rates_hz"]["peripheral"] is None  # no aux events
    # Wireless receipt stats over trailing 60 s
    assert n1["wireless"]["datagram_rate_hz"] == pytest.approx(12/60, rel=0.05)
    assert n1["wireless"]["avg_bytes"] == 128
    assert n1["wireless"]["sequence_gaps"] == 1  # payload_seq 6 -> 8
    # Offset-inclusive latency approximation: node clock is 40 ms behind host
    assert n1["latency_ms_estimate"] == pytest.approx(40., abs=2.)
    assert "offset" in n1["latency_basis"]
    # node_health snapshot
    assert n1["health"]["rssi"] == -55
    assert n1["health"]["heap_free"] == 151_000
    assert n1["health"]["telemetry_drops"] == 2
    assert n1["health"]["csi_drops"] == 1
    assert n1["health"]["association_uptime_s"] == 3_500

    n2 = nodes["radar2"]
    assert n2["rates_hz"]["csi"] == pytest.approx(30/60, rel=0.05)
    # One missing sequence over a span of 30 in the trailing 10 min
    assert n2["csi_gap_fraction_10m"] == pytest.approx(1/30, rel=0.05)
    assert n2["health"]["rssi"] == -61


def test_links_block(live_app):
    st = live_app.state()
    assert len(st["links"]) == 1
    link = st["links"][0]
    assert link["id"] == "csi1"
    assert link["source"] == "dedicated ESP-NOW link"
    assert link["rate_hz"] == pytest.approx(30/60, rel=0.05)


def test_state_json_safe(live_app):
    st = live_app.state()
    # encode() forbids NaN and non-finite values
    encode(st["nodes"])
    encode(st["links"])
    if "room_layout" in st:
        encode(st["room_layout"])


def test_serial_only_recording_defaults(tmp_path):
    source = build_acquisition(tmp_path/"acq", transport=None, wireless=False)
    tracker = PA.NodesTracker(source)
    now = tracker.poll()
    assert now is not None
    nodes, links = tracker.snapshot(now)
    by_id = {n["id"]: n for n in nodes}
    for n in by_id.values():
        assert n["transport"] == "serial"  # default for old recordings
        assert n["wireless"] is None       # no wireless_receipt events
        assert n["latency_ms_estimate"] is None
        assert n["health"] is None         # no node_health events
    assert by_id["radar1"]["rates_hz"]["radar"] == pytest.approx(40/60, rel=0.05)
    assert len(links) == 1 and links[0]["id"] == "csi1"
    assert links[0]["motion_index"] is None  # no live wifi diagnostics passed


def test_room_layout_absent_omits_key(live_app):
    st = live_app.state()
    assert "room_layout" not in st
    for n in st["nodes"]:
        assert n["room"] is None


def test_room_layout_present_surfaced_verbatim(live_app):
    layout = dict(
        nodes={MAC1: dict(room_label="Bedroom", x=1.0, y=2.0),
               MAC2: dict(room_label="Hallway", x=4.0, y=2.0)},
        rooms={"Bedroom": {"polygon": "bedroom-rect"}, "Hallway": {"polygon": "hall-rect"}})
    (live_app.data/"room_layout.json").write_text(json.dumps(layout))
    try:
        st = live_app.state()
        assert st["room_layout"] == layout
        rooms = {n["id"]: n["room"] for n in st["nodes"]}
        assert rooms == {"radar1": "Bedroom", "radar2": "Hallway"}
    finally:
        (live_app.data/"room_layout.json").unlink()
    assert "room_layout" not in live_app.state()


def test_replay_mode_without_source_has_null_nodes():
    app = PA.create_app()
    try:
        st = app.state()
        assert st["nodes"] is None
        assert st["links"] is None
        assert "room_layout" not in st
    finally:
        app.close()
