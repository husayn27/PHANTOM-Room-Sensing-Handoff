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


def test_empty_reference_requires_coverage_and_does_not_fit_model():
    ref=W.EmptyReference(0)
    p=points(55)
    for row in p:row['host_ns']+=15_000_000_000
    ref.update(p,25_000_000_000)
    assert ref.state=='COMPLETE'
    assert ref.reference['kind']=='OPERATOR_CONFIRMED_EMPTY'
    assert len(ref.reference['shape_db'])==56
    assert ref.reference['affects'].endswith('model unchanged')
    missing=W.EmptyReference(0)
    missing.update([],25_000_000_000)
    assert missing.state=='FAILED' and missing.reference is None


def test_complex_iq_layout_and_phase_detrending():
    import json
    import phantom_wifi_raw as R
    raw=np.zeros(256,dtype=int)
    raw[128:]=np.tile([3,4],64)
    row=dict(len='256',sig_mode='1',bandwidth='0',stbc='0',secondary_channel='0',data=json.dumps(raw.tolist()))
    z=R.complex_csi(row)
    assert np.all(z==4+3j)
    assert np.allclose(R.sanitize(z[None,:]),0,atol=1e-12)
    raw[128]=128;row['data']=json.dumps(raw.tolist())
    with pytest.raises(ValueError):R.complex_csi(row)


def test_benchmark_partition_keeps_whole_trials():
    import phantom_wifi_benchmark as B
    rows=[dict(block=b,trial=f'{b}-{label}',label=label,eval=True) for b in [1,2,3] for label in range(3)]
    train,test=B.partition(rows,1)
    assert {r['trial'] for r in train}.isdisjoint(r['trial'] for r in test)
    rows.append(dict(block=2,trial='1-0',label=0,eval=True))
    with pytest.raises(ValueError):B.partition(rows,1)


def test_unlabeled_session_never_gets_accuracy(tmp_path):
    import json
    from phantom_wifi_sessions import evaluate
    path=tmp_path/'session.jsonl'
    records=[dict(kind='header',environment=dict(id='bedroom')),
             dict(kind='decision',scored=False,simulated=False,truth=None)]
    path.write_text(''.join(json.dumps(r)+'\n' for r in records))
    report=evaluate([path])
    assert report['status']=='NOT_MEASURED' and report['groups']==[]
