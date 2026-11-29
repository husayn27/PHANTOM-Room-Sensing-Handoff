import hashlib, subprocess
from pathlib import Path
root=Path(__file__).parent/'backups';parts=[]
for i in range(16):
 p=root/f'tx-part-{i:02d}.bin'
 for attempt in range(3):
  r=subprocess.run(['esptool','--port','/dev/cu.usbserial-0001','--baud','115200','read-flash',hex(i*262144),'0x40000',str(p)],capture_output=True,text=True)
  if r.returncode==0 and p.exists() and p.stat().st_size==262144: break
  print(f'part {i}, attempt {attempt+1}: read failed',flush=True)
 else: raise SystemExit(f'Failed part {i}; no backup claimed')
 p.chmod(0o600);parts.append(p)
 print(f'Verified part {i+1}/16',flush=True)
out=root/'tx-3076f59440f8-original.bin'
out.write_bytes(b''.join(p.read_bytes() for p in parts));out.chmod(0o600)
print('BACKUP_COMPLETE sha256='+hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
