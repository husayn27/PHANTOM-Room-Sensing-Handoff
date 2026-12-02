"""Opt-in classroom device sessions and a local elevator-demand simulation."""
import json
import secrets
import time
from collections import deque
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler
from threading import Lock

PAGE = """<!doctype html><meta name=viewport content="width=device-width,initial-scale=1"><title>PHANTOM classroom</title>
<style>body{max-width:36em;margin:12vh auto;padding:1em;font:19px system-ui}button{padding:.7em;font:inherit}</style>
<h1>Classroom check-in</h1><p>Keep this page open while participating. Leaving records your checkout for the elevator simulation.</p>
<button id=j>Check in</button> <button id=l>Leaving classroom</button><p id=s aria-live=polite></p>
<script>
async function act(action){try{const r=await fetch('/'+action,{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});if(!r.ok)throw Error();
const v=await r.json();j.disabled=v.active;l.disabled=!v.active;s.textContent=v.active?'Checked in':'Checked out';}
catch{s.textContent='Connection unavailable'}}
j.onclick=()=>act('join');l.onclick=()=>act('leave');act('ping');setInterval(()=>act('ping'),5000);
</script>"""


class Classroom:
    def __init__(self):
        self.lock = Lock()
        self.active = {}
        self.departures = {}
        self.motion = float('-inf')
        self.called = float('-inf')
        self.events = deque(maxlen=20)

    def _update(self,now):
        self.active = {k:t for k,t in self.active.items() if now-t<30}
        self.departures = {k:t for k,t in self.departures.items() if now-t<30}
        if len(self.departures)>=2 and now-self.motion<=15 and now-self.called>=60:
            self.events.append(dict(time=time.strftime('%H:%M:%S'),devices=len(self.departures)))
            self.called=now
            self.departures.clear()

    def action(self,action,token,now):
        with self.lock:
            self._update(now)
            if action=='join':
                token=token or secrets.token_urlsafe(24)
                self.departures.pop(token,None)
                self.active[token]=now
            elif action=='ping' and token in self.active:
                self.active[token]=now
            elif action=='leave' and token in self.active:
                del self.active[token]
                self.departures[token]=now
            self._update(now)
            return token,token in self.active

    def observe_motion(self,now):
        with self.lock:
            self.motion=now
            self._update(now)

    def state(self,now):
        with self.lock:
            self._update(now)
            return dict(active=len(self.active),departures=len(self.departures),events=list(self.events))


def participant_handler(flow):
    class Handler(BaseHTTPRequestHandler):
        def respond(self,mime,body,token=None):
            self.send_response(200)
            self.send_header('Content-Type',mime)
            self.send_header('Cache-Control','no-store')
            if token:
                self.send_header('Set-Cookie',f'participant={token}; HttpOnly; SameSite=Strict; Path=/')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path!='/':
                return self.send_error(404)
            self.respond('text/html; charset=utf-8',PAGE.encode())

        def do_POST(self):
            if self.path not in ('/join','/leave','/ping'):
                return self.send_error(404)
            if self.headers.get('Content-Type')!='application/json' or self.headers.get('Content-Length')!='2' or self.rfile.read(2)!=b'{}':
                return self.send_error(400)
            cookie=SimpleCookie()
            cookie.load(self.headers.get('Cookie',''))
            value=cookie.get('participant')
            token=value.value if value and len(value.value)==32 and all(c.isalnum() or c in '_-' for c in value.value) else None
            token,active=flow.action(self.path[1:],token,time.monotonic())
            self.respond('application/json',json.dumps(dict(active=active)).encode(),token if self.path=='/join' else None)

        def log_message(self,*args):
            pass
    return Handler
