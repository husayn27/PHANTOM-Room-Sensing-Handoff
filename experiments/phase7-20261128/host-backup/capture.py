"""Capture unlabelled ESP-CSI CSV and host timing without modifying payloads."""
import argparse, csv, json, time
from pathlib import Path
import serial
p=argparse.ArgumentParser()
p.add_argument('--port',required=True)
p.add_argument('--reset',action='store_true',help='Reset receiver to obtain CSV header')
p.add_argument('--seconds',type=float,default=15)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
if not 0<a.seconds<=3600: p.error('seconds must be in (0, 3600]')
a.output.mkdir(parents=True,exist_ok=False)
rows=bad=0; header=None; lengths={}; first=None; last=None
with serial.Serial(a.port,115200,timeout=.25) as s, (a.output/'serial.txt').open('w') as raw, (a.output/'packets.csv').open('w',newline='') as packets, (a.output/'host_timing.jsonl').open('w') as timing:
    writer=csv.writer(packets)
    s.dtr=False; s.rts=False
    if a.reset:
        s.rts=True; time.sleep(.1); s.rts=False
    start=time.monotonic()
    while time.monotonic()-start<a.seconds:
        line=s.readline().decode('utf-8',errors='replace').strip()
        now=time.monotonic_ns()
        if not line: continue
        raw.write(line+'\n')
        if line.startswith('type,id,mac,'):
            header=next(csv.reader([line])); writer.writerow(header); continue
        if not line.startswith('CSI_DATA,'): continue
        try:
            if header is None: raise ValueError('no header')
            values=next(csv.reader([line]))
            if len(values)!=len(header): raise ValueError('column count')
            d=dict(zip(header,values)); csi=json.loads(d['data'])
            if len(csi)!=int(d['len']) or any(type(v)is not int or not -128<=v<=127 for v in csi): raise ValueError('CSI payload')
            writer.writerow(values)
            timing.write(json.dumps({'row':rows,'host_monotonic_ns':now,'device_time_us':int(d['local_timestamp']),'upstream_id':int(d['id'])})+'\n')
            lengths[str(len(csi))]=lengths.get(str(len(csi)),0)+1
            first=now if first is None else first; last=now; rows+=1
        except (ValueError,KeyError,TypeError): bad+=1
summary={'port':a.port,'label':'unknown / quality pilot, not ground truth','accepted_packets':rows,'malformed_packets':bad,'payload_lengths_bytes':lengths,'observed_host_packet_rate_hz':(rows-1)/((last-first)/1e9) if rows>1 else None}
(a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
