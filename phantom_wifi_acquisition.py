"""Read-only acquisition audit and serial-capacity projections. Never opens hardware.

Projected higher rates are explicitly not physical measurements. Each measurement
is bound to a collector folder, timestamp range and host process identifiers.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import subprocess
import time
import urllib.request

import numpy as np


def state(url):
    return json.load(urllib.request.urlopen(url+'/api/state',timeout=5))


def cpu(pid):
    p=subprocess.run(['ps','-p',str(pid),'-o','%cpu=,rss='],capture_output=True,text=True)
    vals=p.stdout.split()
    return None if len(vals)!=2 else dict(cpu_pct=float(vals[0]),rss_bytes=int(vals[1])*1024)


def audit(source,seconds=30,collector='http://127.0.0.1:8772',pids=()):
    source=Path(source).resolve();initial=state(collector)
    if Path(initial['root']).resolve()!=source:raise ValueError('Collector/source mismatch')
    files={b:source/b/'serial.bin' for b in ['radar1','radar2']}
    sizes={b:p.stat().st_size for b,p in files.items()}
    began=time.monotonic();samples=[]
    while time.monotonic()-began<seconds:
        d=state(collector)
        streams={b:dict(status=v['status'],hz=v['report_hz'],frames=v['frames'],epoch=v['epoch']) for b,v in d['radars'].items()}
        for s,v in {'csi1':d['csi'],**d['peripherals']}.items():
            streams[s]=dict(status=v['status'],hz=v['report_hz'],frames=v['frames'])
        samples.append(dict(elapsed_s=time.monotonic()-began,streams=streams,processes={str(p):cpu(p) for p in pids}))
        time.sleep(min(1.,max(.01,seconds-(time.monotonic()-began))))
    elapsed=time.monotonic()-began
    lengths=defaultdict(list);bandwidth={}
    for b,p in files.items():
        with p.open('rb') as f:f.seek(sizes[b]);raw=f.read()
        bandwidth[b]=len(raw)/elapsed
        for line in raw.splitlines(keepends=True):
            kind=line.split(b',')[0].decode(errors='replace')
            if kind in ('CSI_DATA','PHANTOM_UART_V1','PHANTOM_AUX_V1'):lengths[kind].append(len(line))
    csi_bytes=statistics.mean(lengths['CSI_DATA']) if lengths['CSI_DATA'] else None
    projected=[]
    if csi_bytes:
        overhead=10*statistics.mean(lengths.get('PHANTOM_UART_V1',[80]))+10*statistics.mean(lengths.get('PHANTOM_AUX_V1',[50]))
        for hz in [5,20,50,100,200]:
            needed=hz*csi_bytes+overhead
            projected.append(dict(rate_hz=hz,required_bytes_s=needed,projection_only=True,
                baud=[dict(baud=baud,utilization=needed/(baud/10),under_80pct=needed/(baud/10)<.8) for baud in [115200,460800,921600,1000000,2000000]]))
    return dict(schema='phantom-acquisition-audit-v1',source=str(source),unlabeled=True,elapsed_s=elapsed,
                serial_bytes_s=bandwidth,line_sizes={k:dict(n=len(v),mean=float(statistics.mean(v)),p95=float(np.quantile(v,.95))) for k,v in lengths.items()},
                samples=samples,higher_rate_projections=projected,
                projection_basis='8N1: baud/10 bytes per second; existing text CSI plus 10 Hz radar and auxiliary output. No physical higher-rate test implied.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=30);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--pid',type=int,action='append',default=[])
    args=p.parse_args();report=audit(args.source,args.seconds,pids=args.pid)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k not in ['samples']},indent=2))
