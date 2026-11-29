"""Report basic quality; never assign activity labels or run incompatible models."""
import csv,json,statistics,sys
from pathlib import Path
root=Path(sys.argv[1]);rows=list(csv.DictReader((root/'packets.csv').open()))
if not rows: raise SystemExit('No CSI packets: link not verified')
t=[int(r['local_timestamp']) for r in rows];ids=[int(r['id']) for r in rows]
dt=[(b-a)/1e6 for a,b in zip(t,t[1:])]
report={'packets':len(rows),'source_macs':sorted({r['mac'] for r in rows}),'channels':sorted({r['channel'] for r in rows}),'bandwidth_flags':sorted({r['bandwidth'] for r in rows}),'sig_modes':sorted({r['sig_mode'] for r in rows}),'stbc_flags':sorted({r['stbc'] for r in rows}),'payload_lengths_bytes':sorted({int(r['len']) for r in rows}),'first_word_invalid_packets':sum(int(r['first_word'])!=0 for r in rows),'positive_device_spacing_s':{'min':min(dt),'median':statistics.median(dt),'max':max(dt)} if dt and min(dt)>0 else None,'nonincreasing_device_times':sum(x<=0 for x in dt),'upstream_id_missing_increments':sum(max(0,b-a-1) for a,b in zip(ids,ids[1:])),'upstream_id_nonincreasing':sum(b<=a for a,b in zip(ids,ids[1:])),'label':'unknown; quality pilot only'}
(root/'quality.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
