"""Calibrate and score one physical ESP32 path using receiver-time CSI windows."""
import json
import math
import statistics
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

import numpy as np
import serial
from csi_metrics import CARRIERS

from csi_serial import open_no_reset
from phantom_sentry import MotionSentry
from phantom_usb_zones import ROOT, THIRD, TX_MAC, board_id


class PathTest:
    def __init__(self, folder):
        self.folder = folder
        self.detector = MotionSentry()
        self.arrivals = deque(maxlen=256)
        self.history = deque(maxlen=40)
        self.threshold = None
        self.active = None
        self.last_result = None
        self.lock = threading.Lock()
        self.error = ''
        self.cloud_frames = deque(maxlen=42)
        self.reference_frames = []
        self.reference_shape = None
        self.reference_id = None

    def accept(self, line, now):
        self.finish(now)
        before = self.detector.last_window
        packet = self.detector.accept(line, now)
        if packet is None:
            return
        self.arrivals.append(now)
        if not self.cloud_frames or now-self.cloud_frames[-1][0]>=0.19:
            spectrum = 20*np.log10(np.maximum(packet['spectrum'],1))
            shape = spectrum-np.median(spectrum)
            self.cloud_frames.append((now,shape))
            if self.active and self.active['mode']=='baseline':
                self.reference_frames.append(shape)
        if self.active:
            self.active['packets'].append([now-self.active['start'], line])
        if self.detector.last_window != now or before == now:
            return
        value = self.detector.last_swing
        self.history.append((now, value))
        if self.active and now-self.active['start'] >= 1:
            self.active['windows'].append([now-self.active['start'], value])

    def start(self, mode, now):
        self.finish(now)
        if self.active or not self.history or now-self.history[-1][0] > 1.5:
            raise ValueError('Wait for fresh receiver windows and the current test to finish.')
        if mode not in ('baseline','walk','still') or (mode != 'baseline' and self.threshold is None):
            raise ValueError('Record the quiet reference first.')
        if mode=='baseline':
            self.reference_frames.clear()
        self.active = dict(mode=mode,start=now,start_utc=time.time(),windows=[],packets=[],
                           duration=30 if mode=='baseline' else 8,threshold=self.threshold)

    def finish(self, now):
        run = self.active
        if not run or now < run['start']+run['duration']:
            return
        rows = run['windows']
        times = [0]+[t for t,_ in rows]+[run['duration']]
        values = [v for _,v in rows]
        if len(rows)<run['duration']-2 or max(b-a for a,b in zip(times,times[1:]))>2.1:
            result = 'Incomplete coverage · repeat trial'
        elif run['mode']=='baseline':
            median = statistics.median(values)
            mad = statistics.median(abs(v-median) for v in values)
            self.threshold = max(0.5, median+3*1.4826*mad, sorted(values)[math.ceil(.95*len(values))-1])
            run['threshold'] = self.threshold
            if self.reference_frames:
                self.reference_shape = np.median(self.reference_frames,axis=0)
                self.reference_id = str(uuid4())
                run["reference_id"] = self.reference_id
            result = f'Reference ready · threshold {self.threshold:.2f} dB'
        else:
            hits = [t for t,v in rows if v>run['threshold']]
            run['first_above_s'] = hits[0] if hits else None
            if run['mode']=='walk':
                result = 'Walk detected' if hits else 'Walk missed'
            else:
                result = 'False alert during still control' if hits else 'Still control passed'
        run['result'] = result
        self.folder.mkdir(parents=True,exist_ok=True)
        path = self.folder/(str(uuid4())+'.json')
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(run))
        tmp.replace(path)
        self.last_result = result
        self.active = None

    def cloud(self, now):
        points = []
        if self.reference_shape is not None:
            for stamp,shape in self.cloud_frames:
                elapsed = stamp-now+8
                if elapsed>=0:
                    points.extend([round(elapsed,2),carrier,round(float(delta),2)]
                                  for carrier,delta in zip(CARRIERS,shape-self.reference_shape))
        status = 'Live · last eight seconds'
        if self.reference_shape is None:
            status = 'Record a quiet reference on the dashboard to begin.'
        elif not self.arrivals or now-self.arrivals[-1]>1.5:
            status = 'Receiver stale · waiting for fresh packets'
        return dict(label='Live CSI',spatial=False,source=status,points=points,reference_id=self.reference_id)

    def state(self, now):
        self.finish(now)
        fresh = bool(self.history and now-self.history[-1][0]<1.5)
        return dict(reference_id=self.reference_id,rate=sum(now-t<2 for t in self.arrivals)/2, fresh=fresh,
                    variation=self.history[-1][1] if fresh else None,threshold=self.threshold,
                    history=[(round(now-t,2),v) for t,v in self.history if now-t<40],
                    result=self.last_result,error=self.error,mode=self.active and self.active['mode'],
                    remaining=math.ceil(self.active['duration']-(now-self.active['start'])) if self.active else 0)


def main():
    ports = sorted(Path('/dev').glob('cu.usbserial*'))
    if len(ports)!=2:
        raise SystemExit('Connect boards 1 and 3 using USB and unplug board 2.')
    boards = {board_id(p):str(p) for p in ports}
    if set(boards)!={TX_MAC,THIRD}:
        raise SystemExit('The two connected boards must be transmitter 1 and receiver 3.')
    test = PathTest(ROOT/'recordings/single-path-study')
    stop = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def reply(self,code,kind,data):
            self.send_response(code)
            self.send_header('Content-Type',kind)
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ('/','/live'):
                return self.reply(200,'text/html; charset=utf-8',(ROOT/'phantom_single_path.html').read_bytes())
            if self.path=='/cloud':
                page=(ROOT/'phantom_cloud_view.html').read_text().replace('/*DATA*/null','[]')
                return self.reply(200,'text/html; charset=utf-8',page.encode())
            if self.path=='/cloud/state':
                with test.lock:
                    frame=test.cloud(time.monotonic())
                return self.reply(200,'application/json',json.dumps(frame).encode())
            if self.path!='/state':
                return self.send_error(404)
            with test.lock:
                data = test.state(time.monotonic())
            self.reply(200,'application/json',json.dumps(data).encode())

        def do_POST(self):
            if self.path not in ('/baseline','/walk','/still'):
                return self.send_error(404)
            try:
                with test.lock:
                    test.start(self.path[1:],time.monotonic())
            except ValueError as exc:
                return self.reply(409,'text/plain',str(exc).encode())
            self.reply(200,'text/plain',b'OK')

        def log_message(self,*args):
            pass

    def read(stream):
        try:
            while not stop.is_set():
                line = stream.readline(2048).decode('ascii',errors='replace').strip()
                with test.lock:
                    test.accept(line,time.monotonic())
        except OSError as exc:
            with test.lock:
                test.error = f'Receiver disconnected. Reconnect and restart the launcher. {exc}'

    with ThreadingHTTPServer(('127.0.0.1',8783),Handler) as server:
        with open_no_reset(serial.Serial,boards[THIRD],stop,lambda _:None,1) as stream:
            stream.baudrate = 921600
            thread = threading.Thread(target=read,args=(stream,),daemon=True)
            thread.start()
            url='http://127.0.0.1:8783/live'
            print(f'Board 1: {boards[TX_MAC]} · board 3: {boards[THIRD]}\n{url}',flush=True)
            webbrowser.open(url)
            try:
                server.serve_forever()
            finally:
                stop.set()
                thread.join(2)


if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
