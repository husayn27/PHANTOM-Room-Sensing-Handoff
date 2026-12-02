"""Estimate an enrolled client's 2-D position from calibrated, same-height Wi-Fi observers.

CLI: python phantom_device_position.py config.json observations.jsonl LAPTOP-01
Config fields: room_m [width,length], registry_path, anchors keyed by observer_id.
Each anchor needs xy_m, rssi_at_1m and path_loss_exponent from site calibration.
Input uses the DeviceRegistry observation schema and synchronized epoch nanoseconds.
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from device_registry import DeviceRegistry, validate_observation


def locate(config, observations, device, supported, now_ns):
    if supported.get(device,{}).get('telemetry_method') != 'wifi_client':
        return dict(status='Requires an enrolled Wi-Fi client')
    room=np.asarray(config['room_m'],dtype=float)
    if room.shape!=(2,) or not np.isfinite(room).all() or np.any(room<=0):
        raise ValueError('Expected two positive room dimensions')
    groups=defaultdict(list)
    for rec in observations:
        validate_observation(rec)
        anchor=rec['observer_id']
        if (rec['enrolled_id']==device and rec.get('payload_ok') is True and anchor in config['anchors']
                and 0<=now_ns-rec['t_ns']<=1_000_000_000):
            groups[anchor].append(rec['rssi'])
    if len(groups)<3:
        return dict(status='Waiting for three distinct observers',observers=len(groups))
    coords,ranges=[],[]
    for key, samples in groups.items():
        a=config['anchors'][key]
        xy=np.asarray(a['xy_m'],dtype=float)
        ref,exponent=float(a['rssi_at_1m']),float(a['path_loss_exponent'])
        if (xy.shape!=(2,) or not np.isfinite(xy).all() or np.any(xy<0) or np.any(xy>room)
                or not -110<=ref<=0 or not 1<=exponent<=8):
            raise ValueError('Invalid anchor coordinates or calibration')
        coords.append(xy)
        ranges.append(10**((ref-np.median(samples))/(10*exponent)))
    xy=np.array(coords)
    singular=np.linalg.svd(xy-xy.mean(0),compute_uv=False)
    if singular[0]==0 or singular[1]<.05*singular[0]:
        return dict(status='Observer geometry insufficient')
    def residual(pos):
        return np.linalg.norm(xy-pos,axis=1)-ranges
    result=least_squares(residual,xy.mean(0),bounds=([0,0],room),loss='soft_l1')
    return dict(status='Estimated',device=device,xy_m=result.x.tolist(),observers=len(groups),
                range_fit_rms_m=float(np.sqrt(np.mean(result.fun**2))))


def demo():
    anchors={'N1':[0,0],'N2':[6,0],'N3':[0,5]}
    config=dict(room_m=[6,5],anchors={k:dict(xy_m=v,rssi_at_1m=-40,path_loss_exponent=2) for k,v in anchors.items()})
    p=np.array([2,3])
    obs=[dict(t_ns=1,observer_id=k,enrolled_id='LAPTOP-01',payload_ok=True,
              rssi=-40-20*np.log10(np.linalg.norm(p-v))) for k,v in anchors.items()]
    supported={'LAPTOP-01':{'telemetry_method':'wifi_client'}}
    return dict(source='Synthetic geometry check',target_m=p.tolist(),
                two=locate(config,obs[:2],'LAPTOP-01',supported,1),
                three=locate(config,obs,'LAPTOP-01',supported,1))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config',type=Path)
    parser.add_argument('observations',type=Path)
    parser.add_argument('device')
    args=parser.parse_args()
    config=json.loads(args.config.read_text())
    registry=DeviceRegistry(args.config.parent/config['registry_path'])
    with args.observations.open() as f:
        print(json.dumps(locate(config,(json.loads(s) for s in f if s.strip()),args.device,registry.supported(),time.time_ns())))
