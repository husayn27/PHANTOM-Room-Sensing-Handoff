"""Three-board CSI dashboard on USB. The sensing packets still travel over Wi-Fi."""
from collections import deque
import json
import joblib
import numpy as np
from csi_metrics import CARRIERS
from public_csi.train import windows
import os
import re
import shutil
import subprocess
import threading
import time
import webbrowser
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import serial
from csi_serial import open_no_reset
from phantom_pair import RX_MAC, TX_MAC
from phantom_crossing_session import CrossingSession
from phantom_sentry import MotionSentry
from phantom_fast_model_study import features as fast_features
from phantom_zones import Zones

ROOT=Path(__file__).resolve().parent
THIRD='30:76:f5:93:70:c4'
NAMES={TX_MAC:'Transmitter',RX_MAC:'Table receiver',THIRD:'Door receiver'}
PORT=int(os.environ.get('PHANTOM_USB_PORT','8782'))
URL=f'http://127.0.0.1:{PORT}/live'


ESPTOOL=shutil.which('esptool') or '/Library/Frameworks/Python.framework/Versions/3.11/bin/esptool'

def board_id(p):
    probe=subprocess.run([ESPTOOL,'--port',str(p),'read-mac'],capture_output=True,text=True,timeout=12)
    match=re.search(r'^MAC:\s*([a-fA-F0-9:]{17})',probe.stdout,re.M)
    if probe.returncode or not match:
        raise OSError(f'Unable to identify {p}. Close other serial monitors and rerun. '+(probe.stdout+probe.stderr)[-400:])
    mac=match[1].lower()
    return mac


def identify():
    ports=sorted(Path('/dev').glob('cu.usbserial*'))
    if len(ports)!=3:
        raise SystemExit(f'Found {len(ports)} USB serial ports; connect all three PHANTOM boards with data cables.')
    found={}
    for p in ports:
        mac=board_id(p)
        if mac not in NAMES or mac in found:
            raise SystemExit(f'Unexpected hardware ID {mac} on {p}.')
        found[mac]=str(p)
        print(f'{NAMES[mac]}: {p}',flush=True)
    return found


def ensure_observer(port):
    with open_no_reset(serial.Serial,port,threading.Event(),lambda _:None,1) as stream:
        stream.baudrate=921600
        end=time.monotonic()+3
        while time.monotonic()<end:
            if stream.readline(2048).startswith(b'PHANTOM_USB3_V1,'):
                return
    print('Board 3 needs the USB CSI observer. This replaces its current firmware. Boards 1 and 2 retain theirs.')
    if input('Type FLASH to install it on board 3: ').strip()!='FLASH':
        raise SystemExit('Upload cancelled.')
    # Recheck after the prompt in case a cable was moved.
    if identify()[THIRD]!=port:
        raise SystemExit('USB assignment changed. Rerun the launcher.')
    backup_dir = ROOT / 'backups'
    backup_dir.mkdir(exist_ok=True)
    from datetime import datetime
    backup = backup_dir / ('observer-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f') + '.bin')
    subprocess.run([ESPTOOL, '--port', port, 'read-flash', '0', 'ALL', str(backup)], check=True)
    if backup.stat().st_size < 1024 * 1024:
        raise SystemExit('Incomplete observer flash backup.')
    subprocess.run([ESPTOOL, '--port', port, 'verify-flash', '0', str(backup)], check=True)
    cli=str(ROOT/'.device-tools/arduino-cli')
    build=str(ROOT/'.device-tools/usb-build')
    sketch=str(ROOT/'firmware-experiments/UsbCsi')
    subprocess.run([cli,'compile','--fqbn','esp32:esp32:esp32','--build-path',build,sketch],check=True)
    subprocess.run([cli,'upload','--fqbn','esp32:esp32:esp32','--port',port,'--input-dir',build,sketch],check=True)


class Hub:
    def __init__(self,folder):
        self.zones=Zones(folder)
        self.session=CrossingSession(Path(folder).parent/"crossing-sessions")
        self.lock=threading.Lock()
        self.detectors={mac:MotionSentry() for mac in (RX_MAC,THIRD)}
        self.health={mac:'Waiting for serial data' for mac in NAMES}
        self.count={mac:0 for mac in NAMES}
        self.seen={}
        self.motion_model=joblib.load(ROOT/'public_csi/pooled-motion.joblib')
        self.motion_frames={mac:deque(maxlen=2048) for mac in (RX_MAC,THIRD)}
        self.motion_predictions={}
        self.last_eval={}
        self.fast_model=joblib.load(ROOT/'public_csi/pooled-fast.joblib')
        self.fast_frames={mac:[] for mac in self.detectors}
        self.fast_predictions={}
        self.arrivals={mac:deque(maxlen=2048) for mac in self.detectors}
        self.rejected={mac:0 for mac in self.detectors}
        self.latest={}
        self.gaps={mac:0 for mac in self.detectors}
        self.last_ids={}
        self.last_motion=None
        self.carriers=(np.abs(CARRIERS)>=6)&(np.abs(CARRIERS)<=25)
        self.detail=''

    def accept(self,mac,line,now):
        with self.lock:
            self.seen[mac]=now
            if mac==TX_MAC:
                self.health[mac]='Serial active'
                return
            if line.startswith('PHANTOM_USB3_V1,'):
                f=line.split(',')
                if len(f)==5:
                    self.detail=f'CSI init {f[1]} · sender frames {f[2]} · compatible {f[3]} · queue drops {f[4]}'
            if not line.startswith('CSI_B64,'):
                if not self.count[mac]:
                    self.health[mac]='Serial active · waiting for CSI'
                return
            self.session.accept(NAMES[mac],line,now)
            detector=self.detectors[mac]
            before=detector.last_window
            previous=detector.previous
            packet=detector.accept(line,now)
            if detector.previous == previous:
                self.rejected[mac] += 1
            if detector.previous!=previous and detector.previous is not None and detector.frames:
                self.latest[mac]=dict(rssi=packet['rssi'], channel=packet['channel'], spectrum=packet['spectrum'])
                seq=packet['id']
                if mac in self.last_ids and previous is not None and detector.previous>previous:
                    self.gaps[mac]+=max(0,seq-self.last_ids[mac]-1)
                self.last_ids[mac]=seq
                timestamp=detector.previous
                fast=self.fast_frames[mac]
                if fast and not 0<timestamp-fast[-1][0]<=.2:
                    fast.clear()
                    self.fast_predictions.pop(mac,None)
                if fast and timestamp-fast[0][0]>=.75:
                    times,amps=zip(*fast)
                    vector=fast_features(times,amps)
                    if vector:
                        prediction=self.fast_model.predict(vector)[0]
                        self.fast_predictions[mac]=(now,'Moving' if prediction else 'Quiet')
                    else:
                        self.fast_predictions.pop(mac,None)
                    fast.clear()
                fast.append((timestamp,packet['spectrum']))
                batch=self.motion_frames[mac]
                arrivals=self.arrivals[mac]
                arrivals.append(now)
                while arrivals and now-arrivals[0]>2:
                    arrivals.popleft()
                if batch and not 0<timestamp-batch[-1][0]<=.25:
                    batch.clear()
                    self.last_eval.pop(mac,None)
                    self.motion_predictions.pop(mac,None)
                batch.append((timestamp,np.asarray(detector.frames[-1])[self.carriers]))
                while len(batch)>1 and timestamp-batch[1][0]>=4:
                    batch.popleft()
                if timestamp-batch[0][0]>=4 and timestamp-self.last_eval.get(mac,-10)>=.5:
                    self.last_eval[mac]=timestamp
                    times,amplitudes=zip(*batch)
                    features=windows(times,amplitudes,centered=True)
                    if features:
                        moving=self.motion_model.predict(features)[-1]
                        self.motion_predictions[mac]=(now,'Moving' if moving else 'Quiet')
                        if moving:
                            self.last_motion=now
                    else:
                        self.motion_predictions.pop(mac,None)
            if before!=detector.last_window and detector.last_window==now:
                self.count[mac]+=1
                self.health[mac]='Receiving CSI'
                self.zones.sample(now,0 if mac==RX_MAC else 1,detector.last_swing)

    def state(self,now=None):
        now=time.monotonic() if now is None else now
        with self.lock:
            data=self.zones.state(now)
            data['usb']=[f'{name}: {self.health[m]}'+
                         (f' · {self.count[m]} usable windows' if m!=TX_MAC else '')+
                         (f' · last serial {now-self.seen[m]:.0f}s ago' if m in self.seen else '')
                         for m,name in NAMES.items()]
            data['motion']={NAMES[m]:label if now-stamp<1.5 and self.detectors[m].last_window is not None and now-self.detectors[m].last_window<2 else 'Waiting' for m,(stamp,label) in self.motion_predictions.items()}
            data['fast_motion']={NAMES[m]:label for m,(t,label) in self.fast_predictions.items() if 0<=now-t<1}
            data['rate']={NAMES[m]:sum(now-2<t<=now for t in arrivals)/2 for m,arrivals in self.arrivals.items()}
            data['diagnostics']={NAMES[m]:dict(self.latest[m],counter_gaps=self.gaps[m]) for m in self.latest
                                 if self.arrivals[m] and now-self.arrivals[m][-1]<1}
            data['rejected']={NAMES[m]:n for m,n in self.rejected.items()}
            labels=data['motion'].values()
            if 'Moving' in labels:
                occupancy='Movement observed'
            elif 'Quiet' not in labels:
                occupancy='Sensor unreliable'
            elif self.last_motion is not None and now-self.last_motion<60:
                occupancy='Possibly occupied · recent movement'
            else:
                occupancy='Occupancy unknown'
            data['occupancy']=occupancy
            data['guided']=self.session.state(now)
            data['recording']=self.session.stream is not None
            data['marked_moving']=self.session.moving
            data['detail']=self.detail
            return data


def listen(hub,mac,path,stop):
    verify=False
    while not stop.is_set():
        try:
            if verify and board_id(path)!=mac:
                raise OSError('Different board on original port')
            with open_no_reset(serial.Serial,path,stop,lambda _:None) as port:
                port.baudrate=115200 if mac==TX_MAC else 921600
                while not stop.is_set():
                    line=port.readline(2048)
                    if line:
                        hub.accept(mac,line.decode('ascii',errors='replace').strip(),time.monotonic())
        except (OSError,subprocess.TimeoutExpired) as error:
            with hub.lock:
                hub.health[mac]=f'USB disconnected: {error}'
                if mac in hub.detectors:
                    hub.detectors[mac].reset_stream()
                    hub.motion_frames[mac].clear()
                    hub.motion_predictions.pop(mac,None)
                    hub.last_eval.pop(mac,None)
                    hub.fast_frames[mac].clear()
                    hub.fast_predictions.pop(mac,None)
                    hub.arrivals[mac].clear()
            verify=True
            stop.wait(2)


def play(hub,path,stop):
    from csi_packet import compact_row, decode
    origin=None
    start=time.monotonic()
    if path.suffix=='.jsonl':
        from phantom_dual_replay import frames
        for t,mac,line in frames(path):
            if stop.wait(max(0,start+t-time.monotonic())):
                return
            hub.accept(mac,line,time.monotonic())
        return
    with path.open() as stream:
        for line in stream:
            try:
                t=decode(compact_row(line))['device_us']/1e6
            except ValueError:
                continue
            if origin is None:
                origin=t
            if stop.wait(max(0,start+t-origin-time.monotonic())):
                return
            hub.accept(RX_MAC,line.strip(),time.monotonic())


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--replay',type=Path)
    args=parser.parse_args()
    found={} if args.replay else identify()
    if found:
        ensure_observer(found[THIRD])
    hub=Hub(ROOT/'recordings/usb-zone-trials')
    from phantom_health_history import HealthHistory
    health=HealthHistory(ROOT/'recordings'/'receiver-health.json')
    page=(ROOT/'phantom_zones.html').read_text().replace('<a href="/">Original monitor &amp; motion sentry</a>',
        '<section><h2>USB receiver status</h2><div id="ports"></div><p id="motion"></p><small id="detail"></small></section>').replace(
        "function render(s){","function render(s){el('motion').textContent='Motion model · '+(['Table receiver','Door receiver'].map(k=>k+': '+(s.motion[k]||'Waiting')).join(' | '));el('ports').replaceChildren(...s.usb.map(v=>Object.assign(document.createElement('p'),{textContent:v})));el('detail').textContent=s.detail;").replace(
        'Board 2 reports within-second variation; board 3 reports changes between packets.','Both receivers report within-second CSI variation over USB.')
    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,mime,body):
            self.send_response(status);self.send_header('Content-Type',mime)
            self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
        def do_GET(self):
            if self.path in ('/','/live'):
                html=(ROOT/'phantom_live.html').read_text()
                if not args.replay:
                    html=html.replace('<!-- capture-controls -->','<button id="passive">Record four minutes without prompts</button>')
                    html=html.replace('<!-- event-history -->','<details id="events"><summary>Room alerts · past hour</summary><button id="loadEvents">Refresh history</button><ol id="eventRows"></ol></details>')
                    html=html.replace('<!-- crossing-sync -->','<meta name="crossing-sync" content="enabled">')
                    if health.path.is_file():
                        html=html.replace('<!-- health-report -->','<a href="/receiver-health.json" download>Export receiver health history</a>')
                if args.replay:
                    html=html.replace('PHANTOM live motion monitor','PHANTOM · recorded replay').replace('Room activity heatmap','Recorded room activity heatmap')
                self.reply(200,'text/html; charset=utf-8',html.encode())
            elif self.path=='/motion-events.json' and not args.replay:
                from phantom_motion_log import recent_events
                self.reply(200,'application/json',json.dumps(recent_events(ROOT/'recordings')).encode())
            elif self.path=='/receiver-health.json' and not args.replay and health.path.is_file():
                self.reply(200,'application/json',health.path.read_bytes())
            elif self.path=='/zones':self.reply(200,'text/html; charset=utf-8',page.encode())
            elif self.path=='/zones/state':self.reply(200,'application/json',json.dumps(hub.state()).encode())
            else:self.send_error(404)
        def do_POST(self):
            if args.replay:return self.send_error(405,"Read-only replay")
            if self.path not in ('/zones/action','/guided/start','/guided/mark','/crossings/save'):return self.send_error(404)
            try:
                n=int(self.headers.get('Content-Length','0'))
                if self.headers.get('Content-Type')!='application/json' or not 0<n<=512:raise ValueError('Invalid request')
                body=json.loads(self.rfile.read(n))
                if not isinstance(body,dict):raise ValueError('Invalid action')
                if self.path=='/crossings/save':
                    from phantom_crossing_store import save
                    save(ROOT/'recordings',body)
                    return self.reply(200,'application/json',b'{}')
                with hub.lock:
                    if self.path=='/guided/start':
                        if any(not arrivals or time.monotonic()-arrivals[-1]>1 for arrivals in hub.arrivals.values()):
                            raise ValueError('Both receivers need fresh CSI before recording')
                        hub.session.start(time.monotonic(),passive=body.get('mode')=='passive')
                    elif self.path=='/guided/mark':
                        hub.session.mark(body.get("moving"),time.monotonic())
                    else:
                        hub.zones.action(body,time.monotonic())
                self.reply(200,'application/json',json.dumps(hub.state()).encode())
            except ValueError as e:self.reply(400,'text/plain',str(e).encode())
        def log_message(self,*args):pass
    stop=threading.Event()
    with ExitStack() as stack:
        server=stack.enter_context(ThreadingHTTPServer((os.environ.get('PHANTOM_BIND','0.0.0.0'),PORT),Handler))
        threads=[threading.Thread(target=listen,args=(hub,mac,path,stop),daemon=True) for mac,path in found.items()]
        if found:
            from phantom_motion_log import run as log_motion
            threads.append(threading.Thread(target=log_motion,args=(hub,stop,ROOT/'recordings'),daemon=True))
            threads.append(threading.Thread(target=health.run,args=(hub,stop),daemon=True))
        if args.replay:
            if not args.replay.is_file():
                raise SystemExit('Replay recording missing')
            threads.append(threading.Thread(target=play,args=(hub,args.replay,stop),daemon=True))
        for thread in threads:
            thread.start()
        stack.callback(hub.session.close)
        for thread in threads:
            stack.callback(thread.join,1)
        stack.callback(stop.set)
        print(URL,flush=True);webbrowser.open(URL);server.serve_forever()


if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:pass
