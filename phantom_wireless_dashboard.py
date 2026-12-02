"""Local Wi-Fi-only activity monitor for the existing PHANTOM-LOCAL deployment."""
import json
import os
import threading
import time
import webbrowser
from collections import deque
from contextlib import ExitStack
from getpass import getpass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from phantom_pair import RX_MAC, TX_MAC
from phantom_room_test import ROOT, score
from phantom_wireless import Receiver, key_from_env


from phantom_classroom_flow import Classroom, participant_handler
from phantom_sentry import MotionSentry
from phantom_zones import Zones
from phantom_web_trials import SCENARIOS, Trials


THIRD_MAC = "30:76:f5:93:70:c4"


class Monitor:
    def __init__(self, model, activity_model=None):
        self.model = model
        self.activity_model = activity_model
        self.trials = Trials(model)
        self.frames = deque(maxlen=180)
        self.seen = {}
        self.lock = threading.Lock()
        self.last_device = None
        self.third_links = None
        self.sentry = MotionSentry()
        self.zones = Zones(ROOT/"recordings/zone-trials")
        self.classroom = Classroom()
        self.prepare_until = 0

    def accept(self, host_ns, node, seq, device_us, lines):
        now = host_ns / 1e9
        with self.lock:
            self.seen[node] = now
            if node == THIRD_MAC:
                for line in lines:
                    fields = line.split(',')
                    if len(fields) == 6 and fields[0] == 'PHANTOM_LINKS_V1':
                        try:
                            self.third_links = dict(status=int(fields[1]), links=[
                                [int(fields[i]),float(fields[i+1])] for i in (2,4)])
                            count,value=self.third_links['links'][0]
                            if self.third_links['status']==0 and count!=self.zones.third_count:
                                self.zones.sample(now,1,value)
                            self.zones.third_count=count
                        except ValueError:
                            continue
            if node == RX_MAC:
                if self.last_device is not None and device_us < self.last_device:
                    self.frames.clear()
                self.last_device = device_us
                if now >= self.prepare_until:
                    for line in lines:
                        before=self.sentry.last_window
                        self.sentry.accept(line,now)
                        if self.sentry.last_window==now and before!=now:
                            self.zones.sample(now,0,self.sentry.last_swing)
                    if self.sentry.active and self.sentry.last_window is not None and now-self.sentry.last_window<2:
                        self.classroom.observe_motion(now)
                self.trials.accept(now, lines)
                self.frames.extend((now, line) for line in lines if line.startswith(('CSI_B64,', 'CSI_DATA,')))

    def state(self):
        now = time.monotonic()
        with self.lock:
            frames = [(t,s) for t,s in self.frames if now-t <= 4.8]
            third = self.third_links
            sentry = self.sentry.state(now)
            if now < self.prepare_until:
                sentry['label'] = f'Leave the link quiet · {int(self.prepare_until-now)+1}s'

            ages = {node:round(now-t,1) for node,t in self.seen.items()}
        verdict = 'Waiting for CSI'
        count = 0
        fine = 'Waiting for CSI'
        if frames and now-frames[-1][0] < 1:
            try:
                r = score((s for _,s in frames), self.model, self.activity_model)
                fine = (r.get('fine_predictions') or ['Waiting for a full second'])[-1].replace('_',' ')
                count = r['valid_packets']
                verdict = {'static':'Still · possible occupancy','moving':'Movement','empty':'Possibly empty'}[r['predictions'][-1]] if r['predictions'] else 'Collecting a full window'
            except (ValueError, IndexError, TypeError):
                verdict = 'Waiting for a clean window'
        return dict(classroom=self.classroom.state(now),sentry=sentry,third=third, third_age=ages.get(THIRD_MAC), activity=verdict, fine=fine, packets=count, tx=ages.get(TX_MAC), rx=ages.get(RX_MAC))


PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>PHANTOM · Room monitor</title><style>body{max-width:720px;margin:10vh auto;padding:24px;background:#101a21;color:#ebf1ef;font:18px/1.6 system-ui}h1{font-size:2rem}strong{display:block;color:#8de4cd;font-size:2.6rem}section{padding:24px 0;border-top:1px solid #49606a}p{color:#c2d3d9}</style>
<h1>PHANTOM room monitor</h1><a href="/zones">Open room zone dashboard</a><section><h2>Classroom departure demo</h2><p>Participating devices on PHANTOM-LOCAL can <a href="http://192.168.4.10:8781/">check in here</a>. Arm the motion sentry below.</p><p id="flow"></p><p id="calls"></p></section><section><h2>Motion sentry · board 1 to board 2</h2><strong id="sent">Connecting</strong><button onclick="arm(true)">Calibrate and arm</button> <button onclick="arm(false)">Disarm</button><p>Allow 10 seconds to step away, then keep the link quiet for 20 usable seconds.</p><p id="events"></p></section><section>Wi-Fi activity estimate<strong id=a>Connecting</strong><p>Classroom fine-tune · four-second observation window</p><details><summary>Experimental activity model · 21 labels</summary><p>Latest prediction · <b id=fine>Waiting</b></p><p>This model scored 5 of 10 classroom trials and 0 of 8 trials in the saved room replay.</p></details></section><section><h2>Board 3 sensing links</h2><p id="observer">Waiting for board 3</p></section><section id=h></section><p id=e></p>
<script>const age=x=>x==null?'waiting for first packet':x+' s since last packet';
async function arm(on){try{const r=await fetch('/sentry',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({arm:on})});if(!r.ok)throw Error()}catch{document.getElementById('sent').textContent='Command failed'}}
async function update(){try{const r=await fetch('/state',{cache:'no-store'});if(!r.ok)throw Error();const s=await r.json();render(s.trial);const f=s.classroom;document.getElementById('flow').textContent=f.active+' active device sessions · '+f.departures+' recent checkouts pending';document.getElementById('calls').textContent=f.events.length?'Simulated elevator requests: '+f.events.map(e=>e.time+' ('+e.devices+' checkouts)').join(', '):'No simulated elevator requests';document.getElementById('sent').textContent=s.sentry.label;document.getElementById('events').textContent='Recent alerts: '+(s.sentry.events.slice(-5).join(', ')||'none');const o=document.getElementById('observer');o.textContent=!s.third||s.third_age>3?'Waiting for fresh board 3 telemetry':s.third.status!==0?'Board 3 CSI startup error '+s.third.status:s.third.links.map(([count,v],i)=>'Board '+(i+1)+' → 3: '+count+' CSI packets · '+(v<0?'waiting for consecutive frames':v.toFixed(2)+' dB variation')).join(' | ');a.textContent=s.activity;document.getElementById('fine').textContent=s.fine;h.textContent='Transmitter: '+age(s.tx)+' · Receiver: '+age(s.rx);e.textContent=s.packets+' valid CSI packets in the current buffer · '+s.bad_tags+' authentication errors'}catch{document.getElementById('sent').textContent='Dashboard disconnected';document.getElementById('fine').textContent='Offline';document.getElementById('observer').textContent='Offline';a.textContent='Dashboard disconnected';h.textContent='';e.textContent=''}finally{setTimeout(update,1000)}}update()</script>"""


def main():
    if not os.environ.get('PHANTOM_SENSOR_KEY'):
        os.environ['PHANTOM_SENSOR_KEY'] = getpass('Enter the team telemetry key (hidden): ')
    key = key_from_env()
    with ExitStack() as stack:
        model = stack.enter_context(np.load(ROOT/'public_csi/classroom-htltf.npz', allow_pickle=False))
        from phantom_activity_candidate import MODEL
        monitor = Monitor(model, stack.enter_context(np.load(MODEL, allow_pickle=False)))
        page = PAGE.replace('<script>const age', (ROOT/'phantom_trials.html').read_text()+'<script>const age')
        benchmark = json.dumps(dict(scenarios=list(SCENARIOS),results=json.loads(
            (ROOT/'public_csi/scenario-results.json').read_text()))).encode()
        receivers = []
        for node, port in ((TX_MAC,8790),(RX_MAC,8791),(THIRD_MAC,8792)):
            def callback(t, mac, seq, us, lines, expected=node):
                if mac == expected:
                    monitor.accept(t, mac, seq, us, lines)
            receivers.append(stack.enter_context(Receiver(key,callback,bind='192.168.4.10',port=port)))
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                if self.path not in ('/trial','/sentry','/zones/action'):
                    return self.send_error(404)
                if self.headers.get('Content-Type') != 'application/json':
                    return self.send_error(415)
                try:
                    length = int(self.headers.get('Content-Length', '0'))
                    if not 0 < length <= 512:
                        raise ValueError('Invalid request size')
                    body = json.loads(self.rfile.read(length))
                    if self.path=='/zones/action':
                        if not isinstance(body,dict):
                            raise ValueError('Expected a zone action')
                        with monitor.lock:
                            reply=monitor.zones.action(body,time.monotonic())
                        self.send_response(200)
                        self.send_header('Content-Type','application/json')
                        self.end_headers()
                        self.wfile.write(json.dumps(reply).encode())
                        return
                    if self.path == '/sentry':
                        if not isinstance(body,dict) or type(body.get('arm')) is not bool:
                            raise ValueError('Expected an arm command')
                        with monitor.lock:
                            if body['arm']:
                                monitor.sentry.calibrate()
                                monitor.prepare_until=time.monotonic()+10
                            else:
                                monitor.sentry.threshold=None
                                monitor.sentry.calibration=None
                                monitor.sentry.reset_stream()
                                monitor.prepare_until=0
                    elif isinstance(body, dict) and isinstance(body.get('scenario'), str):
                        monitor.trials.start(body['scenario'])
                    elif isinstance(body, dict) and isinstance(body.get('confirm'), bool):
                        monitor.trials.finish(body['confirm'])
                    else:
                        raise ValueError('Unknown trial action')
                except ValueError as exc:
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(str(exc).encode())
                    return
                self.send_response(200)
                self.send_header('Content-Type','application/json')
                self.end_headers()
                self.wfile.write(json.dumps(monitor.trials.state()).encode())

            def do_GET(self):
                if self.path == '/':
                    mime, body = 'text/html', page.encode()
                elif self.path=='/zones':
                    mime,body='text/html',(ROOT/'phantom_zones.html').read_bytes()
                elif self.path=='/zones/state':
                    with monitor.lock:
                        state=monitor.zones.state(time.monotonic())
                    mime,body='application/json',json.dumps(state).encode()
                elif self.path == '/bench':
                    mime, body = 'application/json', benchmark
                elif self.path == '/state':
                    state = monitor.state()
                    state['trial'] = monitor.trials.state()
                    state['bad_tags'] = sum(v['bad_tag'] for r in receivers for v in r.stats_snapshot().values())
                    mime, body = 'application/json', json.dumps(state).encode()
                else:
                    return self.send_error(404)
                self.send_response(200)
                self.send_header('Content-Type',mime+'; charset=utf-8')
                self.send_header('Cache-Control','no-store')
                self.end_headers()
                self.wfile.write(body)
            def log_message(self,*args):
                pass
        server = stack.enter_context(ThreadingHTTPServer(('127.0.0.1',8780),Handler))
        portal = stack.enter_context(ThreadingHTTPServer(('192.168.4.10',8781),participant_handler(monitor.classroom)))
        threading.Thread(target=portal.serve_forever,daemon=True).start()
        stack.callback(portal.shutdown)
        print('Room monitor: http://127.0.0.1:8780 · Ctrl-C to stop',flush=True)
        webbrowser.open('http://127.0.0.1:8780/zones')
        server.serve_forever()


if __name__ == '__main__':
    try:
        main()
    except OSError as exc:
        raise SystemExit(f'{exc}. Check the PHANTOM-LOCAL address 192.168.4.10 and close any collector using ports 8790–8792.')
    except KeyboardInterrupt:
        pass
