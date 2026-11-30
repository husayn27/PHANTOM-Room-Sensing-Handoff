"""Isolation, missing-data and time-segmentation checks for Wi-Fi inference."""
import numpy as np
import pytest

import phantom_wifi as W


class FrozenModel:
    def predict_proba(self, x):
        assert x.shape == (1, 20)
        return np.array([[.2, .5, .3]])


def points(n=30):
    return [dict(host_ns=(i+1)*200_000_000, epoch=1, sequence=i,
                 values=dict(spectrum=[20+j*.1+np.sin(i*.5+j*.1) for j in range(56)], rssi=-60))
            for i in range(n)]


def test_wifi_standalone_has_only_csi_dependencies():
    p=points()
    d=W.wifi_only(p, p[-1]['host_ns'], FrozenModel())
    assert d['occupancy']=='OCCUPIED'
    assert d['sensors']==['csi1']
    assert d['p_occupied']==pytest.approx(.8)


def test_no_csi_never_falls_back_to_radar():
    assert W.wifi_only([], 10_000_000_000, FrozenModel())['occupancy']=='UNKNOWN'


def test_occupancy_aggregates_both_person_classes():
    d=W.prediction([.4,.3,.3], 'test')
    assert d['occupancy']=='OCCUPIED'
    assert d['uncertain']


def test_radar_path_does_not_access_csi_model():
    class NoCSIAccess:
        cfg=W.A.FUSION
        models={}
    d=W.radar_only({'csi1':points()}, 8_000_000_000, NoCSIAccess())
    assert d['occupancy']=='UNKNOWN'


def test_stale_csi_is_unavailable():
    p=points()
    assert not W.diagnostics(p, 20_000_000_000)['available']


def test_diagnostics_gap_epoch_and_counter_boundaries():
    p=points(40)
    p[25]['epoch']=2
    for x in p[26:]:x['epoch']=2
    d=W.diagnostics(p,p[-1]['host_ns'])
    assert d['packet_count']==15
    assert not d['spectrogram_db']


def test_constant_subcarriers_do_not_produce_nan():
    p=points()
    for x in p:x['values']['spectrum']=[20.]*56
    d=W.diagnostics(p,p[-1]['host_ns'])
    assert np.isfinite(d['correlation']).all()
    assert d['observed_hz']==pytest.approx(5)


def test_transitions_require_known_prior_and_reset_on_outage():
    t=W.Transitions()
    vacant=W.prediction([.9,.05,.05],'test')
    occupied=W.prediction([.1,.8,.1],'test')
    for i in range(8):t.update(vacant,i*400_000_000)
    for i in range(8,16):t.update(occupied,i*400_000_000)
    assert t.events[0]['kind']=='INFERRED_ENTRY'
    t.update(W.prediction(None,'missing'), 6_400_000_000)
    for i in range(17,25):t.update(vacant,i*400_000_000)
    assert len(t.events)==1  # Reconnection cannot become an exit.
