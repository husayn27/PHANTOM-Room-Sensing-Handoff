"""Synthetic checks for the cross-room analysis helpers (no hardware, no large files)."""
import json

import numpy as np
import pytest

import phantom_wifi_crossroom as X
import phantom_wifi_study as S

K = np.r_[np.arange(-28, 0), np.arange(1, 29)]


def synthetic_window(seed=0, packets=20, motion=.05):
    rng = np.random.default_rng(seed)
    t = np.linspace(-3.8, 0, packets)
    amp = 20+5*np.cos(K/9.)[None, :]+motion*rng.standard_normal((packets, 56))*20
    phase = .3*np.sin(K/7.)[None, :]+motion*rng.standard_normal((packets, 56))
    z = amp*np.exp(1j*phase)
    return dict(t=t, amp=np.abs(z), rssi=-60+rng.standard_normal(packets), z=z)


def csi_row(seq, device_us, seed=0):
    """A valid deployed-format CSI_DATA text row (256 int8 I/Q bytes)."""
    rng = np.random.default_rng(seed)
    payload = rng.integers(-128, 128, 256).tolist()
    fields = ["CSI_DATA", str(seq), "1a:00:00:00:00:00", "-60", "1", "1", "0", "0", "1", "1",
              "0", "0", "1", "1", "-96", "0", "11", "0", str(device_us), "0", "47", "1", "256", "1",
              json.dumps(payload).replace(" ", "")]
    # The firmware quotes the JSON payload, which csv.reader relies on to keep commas inside data.
    fields[-1] = '"'+fields[-1]+'"'
    return ",".join(fields)


def write_events(path, csi_seqs=3, radar_frames=4):
    """Small synthetic radar-pair events.jsonl: CSI text rows plus radar packets."""
    lines = []
    for i in range(csi_seqs):
        raw = csi_row(i, 1000*i+1000, seed=i).encode().hex()
        lines.append(dict(index=len(lines), kind="csi_packet", payload=dict(
            host_ns=1_000_000_000*(i+1), epoch=1, device_us=1000*i+1000,
            identity="e0:8c:fe:e6:79:d0", raw_hex=raw)))
    for i in range(radar_frames):
        lines.append(dict(index=len(lines), kind="packet", payload=dict(
            host_ns=500_000_000+500_000_000*i, sensor="radar1",
            values=dict(moving_energy=10+i, stationary_energy=5, reported_state="MOVING"))))
    lines.append(dict(index=len(lines), kind="health", payload=dict(status="OK")))
    path.write_text("".join(json.dumps(e)+"\n" for e in lines))


def test_feature_names_match_vector_width():
    aux = S.base_features(synthetic_window())[1]
    fold = S.FoldTransform().fit([aux, aux, aux], [0, 1, 2])
    row = dict(base=S.base_features(synthetic_window(1))[0])
    assert len(S.vector(row, fold.transform(aux), X.GROUPS)) == len(X.feature_names()) == 70


def test_parse_bedroom_csi_roundtrip(tmp_path):
    p = tmp_path/"events.jsonl"
    write_events(p)
    points = X.parse_bedroom_csi(p)
    assert len(points) == 3
    assert all(len(pt["values"]["spectrum"]) == 56 for pt in points)
    # Stream's internal check (|I+jQ| == decoded spectrum) must hold for the decoded rows.
    stream = S.Stream(points)
    np.testing.assert_allclose(np.abs(stream.z), stream.amp, atol=1e-9)
    assert [pt["host_ns"] for pt in points] == sorted(pt["host_ns"] for pt in points)


def test_parse_bedroom_csi_rejects_bad_rows(tmp_path):
    p = tmp_path/"events.jsonl"
    bad = dict(index=0, kind="csi_packet", payload=dict(host_ns=1, epoch=1,
                                                        raw_hex="4353495f444154412c312c32"))  # too few columns
    p.write_text(json.dumps(bad)+"\n")
    with pytest.raises(ValueError):
        X.parse_bedroom_csi(p)


def test_parse_radar_events_filters_sensor_and_kind(tmp_path):
    p = tmp_path/"events.jsonl"
    write_events(p)
    events = X.parse_radar_events(p, "radar1")
    assert len(events) == 4
    assert [e["moving_energy"] for e in events] == [10., 11., 12., 13.]
    assert X.parse_radar_events(p, "radar2") == []


def test_radar_window_means(tmp_path):
    p = tmp_path/"events.jsonl"
    write_events(p)
    events = X.parse_radar_events(p, "radar1")
    ends = [1_500_000_000, 10_000_000_000]
    means = X.radar_window_means(events, ends, span_ns=1_000_000_000)
    # Window (0.5, 1.5] s (right-open search) holds the frames at 1.0 s and 1.5 s (energies 11, 12).
    assert means[0] == pytest.approx(11.5)
    assert means[1] is None  # no frames -> None, never a fabricated value


def test_shift_metrics():
    rng = np.random.default_rng(0)
    a = rng.standard_normal(200)
    b = rng.standard_normal(200)+2
    assert X.ks_statistic(a, b) > X.ks_statistic(a, a[:200])
    assert X.standardized_shift(a, b) == pytest.approx(2.0, rel=.15)
    assert X.standardized_shift(np.ones(10), np.ones(10)) is None  # degenerate reference std
    assert X.ks_statistic([1.], [1., 2.]) is None


def test_feature_shift_sorted_and_named():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((50, 70))
    b = rng.standard_normal((40, 70))
    b[:, 3] += 5
    shift = X.feature_shift(a, b)
    assert shift[0]["feature"] == X.feature_names()[3]
    assert abs(shift[0]["standardized_mean_shift"]) >= abs(shift[-1]["standardized_mean_shift"])
    with pytest.raises(ValueError):
        X.feature_shift(a[:, :10], b[:, :10])


def test_bedroom_windows_gating():
    rng = np.random.default_rng(2)
    t = np.arange(0, 12_000_000_000, 200_000_000, dtype=np.int64)
    z = (20+rng.standard_normal((len(t), 56)))*np.exp(1j*rng.standard_normal((len(t), 56)))
    points = [dict(host_ns=int(v), epoch=0, sequence=i, iq=z[i],
                   values=dict(spectrum=np.abs(z[i]), rssi=-60., channel=11)) for i, v in enumerate(t)]
    stream = S.Stream(points)
    windows = X.bedroom_windows(points, stream, ends=[6_000_000_000, 8_000_000_000])
    assert len(windows) == 2 and all(w["packets"] >= X.MIN_PACKETS for w in windows)
    # A gap in coverage must drop the window rather than fabricate features.
    sparse = points[:25]
    assert X.bedroom_windows(sparse, S.Stream(sparse), ends=[6_000_000_000]) == []
