"""Read-only complex CSI and phase feasibility analysis on saved serial data.

Linear phase detrending removes packet offsets/slopes; it does not synchronize
independent oscillators or establish usable angle/time-of-flight measurements.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from csi_packet import compact_row
from phantom_hardware import CSI_HEADER

CARRIERS=np.r_[np.arange(-28,0),np.arange(1,29)]


def complex_csi(row):
    if (int(row['len'])!=256 or int(row['sig_mode'])!=1 or int(row['bandwidth'])!=0
            or int(row['stbc'])!=0 or int(row['secondary_channel'])!=0):
        raise ValueError('Unsupported CSI layout')
    payload=np.array(json.loads(row['data']))
    if (payload.shape!=(256,) or not np.issubdtype(payload.dtype,np.integer)
            or np.any(payload < -128) or np.any(payload > 127)):
        raise ValueError('Invalid signed I/Q')
    slots=64+CARRIERS%64
    return payload[2*slots+1]+1j*payload[2*slots]


def sanitize(z):
    phase=np.unwrap(np.angle(z),axis=-1)
    design=np.column_stack([CARRIERS,np.ones(56)])
    trend=phase@np.linalg.pinv(design).T@design.T
    return phase-trend


def analyze(path,limit=1000):
    rows=[]
    with Path(path).open('rb') as f:
        for raw in f:
            if raw.startswith(b'CSI_B64,'):
                try:row=compact_row(raw.decode())
                except (ValueError,UnicodeError):continue
            elif raw.startswith(b'CSI_DATA,'):
                fields=next(csv.reader([raw.decode().strip()]))
                if len(fields)!=len(CSI_HEADER):continue
                row=dict(zip(CSI_HEADER,fields))
            else:continue
            try:z=complex_csi(row)
            except (ValueError,KeyError):continue
            rows.append(z)
            if len(rows)>=limit:break
    if len(rows)<2:raise ValueError('Not enough valid raw CSI')
    z=np.stack(rows);a=np.abs(z);phase=sanitize(z)
    ratio=z[:,1:]/np.where(np.abs(z[:,:-1])>1e-6,z[:,:-1],1+0j)
    return dict(source=str(Path(path).resolve()),packets=len(z),unlabeled=True,subcarriers=56,
                amplitude_mean=a.mean(0).tolist(),amplitude_std=a.std(0).tolist(),
                sanitized_phase_std=phase.std(0).tolist(),
                adjacent_subcarrier_ratio_phase_std=np.angle(ratio).std(0).tolist(),
                raw_preserved=True,phase_deployed=False,
                phase_caveat='Per-packet unwrap and linear detrend only. Removes real propagation slope as well as nuisance phase. Single independent RF chains lack a shared phase reference; no angle, range, gesture or breathing claim follows.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('serial',type=Path);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();result=analyze(args.serial)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:json.dump(result,f,indent=2)
    print('Analyzed',result['packets'],'raw complex CSI packets; phase remains experimental')
