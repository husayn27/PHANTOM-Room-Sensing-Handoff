"""Guided five-stream studio attached read-only to the existing paired collector.

No serial ports, radio changes, or firmware writes. Source hash chains and raw
receipts are reused; completed trials are self-contained and independently sealed.
"""
import argparse
from collections import deque
import hashlib
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import signal
import threading
import time

from phantom_recording import ZERO, encode, identifier, sha, write_new
from phantom_pair import TX_MAC, RX_MAC
from phantom_studio import handler
from phantom_five import FiveRecorder, RATES, CLASSES, aligned, packets, stream_quality, inspect_trial

PLACEMENT = (
    "Keep both USB-powered ESP32s fixed, about 2–3 m apart with the occupied area between them. "
    "Place the two radars about 1–1.5 m high, pointing into the same area from different sides, "
    "not directly at each other. Keep antennas clear of metal. Secure the accelerometer to a fixed "
    "table/support, not a person. Keep the light sensor exposed to room light, away from the monitor "
    "and direct sunlight. Mark a standing spot and a short walking path. Do not move sensors between trials.")

TRIALS = {
    "EMPTY": ("Empty room", 30, 0, "Leave the sensing area completely, including the operator. Stay outside until recording ends."),
    "STATIONARY": ("One stationary person", 30, 1, "One person stands or sits at the marked spot. Remain still with normal breathing."),
    "WALKING": ("One walking person", 30, 1, "One person walks normally back and forth along the marked path. Everyone else stays outside."),
    "TWO_PEOPLE": ("Two people", 30, 2, "Exactly two people remain inside. One stands at the marked spot while the other walks slowly."),
    "ENTRY_EXIT": ("Entry and exit", 50, None, "Start outside. At 10 seconds enter; at 20 seconds stand still; at 30 seconds exit; remain outside to the end."),
    "ENVIRONMENT": ("Environmental disturbance", 30, None, "Keep occupancy fixed at the declared count. Change room lighting or switch a fan on/off without moving sensors. Record the disturbance and actual people present."),
}


class GuidedFive:
    def __init__(self, root, source, session="P7-S01", clock=time.monotonic_ns):
        self.root, self.source_root = Path(root), Path(source).resolve()
        self.clock, self.lock = clock, threading.RLock()
        self.done = threading.Event()
        self.threads = []
        self.session = identifier(session)
        parent=json.loads((self.source_root/"session.json").read_text())
        expected={"radar1":TX_MAC,"radar2":RX_MAC}
        if (parent["schema"]!="phantom-radar-pair-v1"
                or {b["sensor"]:b["mac"] for b in parent["boards"]}!=expected
                or not parent.get("peripherals_wiring_operator_confirmed")):
            raise ValueError("Verified five-stream paired source required")
        for board, mac in expected.items():
            doc=json.loads((self.source_root/board/"session.json").read_text())
            if doc["clock_domain"]!=parent["clock_domain"] or doc["hardware"]["bridge_mac"]!=mac:
                raise ValueError("Source identity or clock domain mismatch")
        self.source=dict(path=str(self.source_root),clock_domain=parent["clock_domain"],
                         session_sha256=sha(self.source_root/"session.json"),receiver_mac=RX_MAC,
                         children={b:sha(self.source_root/b/"session.json") for b in expected})
        self.root.mkdir(parents=True,exist_ok=False)
        self.buffers={s:deque(maxlen=600) for s in RATES}
        self.watermarks={b:0 for b in expected}
        self.caught_up={b:False for b in expected}
        self.source_errors={}
        self.source_rejects={b:0 for b in expected}
        self.phase="SETUP"
        self.config=None
        self.writer=None
        self.pending=None
        self.start_ns=self.end_ns=None
        self.completed=[]
        self.block=1
        self.order=["EMPTY","STATIONARY","WALKING","TWO_PEOPLE","ENTRY_EXIT","ENVIRONMENT"]
        self.next_index=0
        self.closed=False
        write_new(self.root/"run.json",dict(schema="phantom-guided-five-v1",session=self.session,
                  source=self.source,mode="LIVE",physical_sync_verified=False,
                  placement=PLACEMENT,protocol=TRIALS))

    def launch(self):
        for board in self.watermarks:
            t=threading.Thread(target=self.follow,args=(board,),daemon=True)
            self.threads.append(t);t.start()

    def follow(self,board):
        previous=ZERO;index=0
        try:
            with (self.source_root/board/"events.jsonl").open("rb") as journal, \
                    (self.source_root/board/"serial.bin").open("rb") as raw:
                while not self.done.is_set():
                    position=journal.tell()
                    line=journal.readline(262145)
                    if len(line)>262144: raise ValueError("Oversized source journal entry")
                    if not line.endswith(b"\n"):
                        journal.seek(position)
                        with self.lock:self.caught_up[board]=True
                        self.done.wait(.025)
                        continue
                    e=json.loads(line);digest=e.pop("sha256")
                    if (e["index"]!=index or e["previous"]!=previous or
                            hashlib.sha256(encode(e).encode()).hexdigest()!=digest):
                        raise ValueError("Source journal integrity failed")
                    e["sha256"]=digest;index+=1;previous=digest
                    data=None
                    if e["kind"]=="raw_receipt":
                        p=e["payload"]
                        if not 0<p["length"]<=4096:raise ValueError("Invalid raw length")
                        raw.seek(p["offset"]);data=raw.read(p["length"])
                        if len(data)!=p["length"]:raise ValueError("Missing source raw bytes")
                    with self.lock:self.accept(board,e,data)
        except Exception as exc:
            with self.lock:
                self.source_errors[board]=str(exc)
                if self.writer:self.abort("Source reader failed: "+str(exc))

    def accept(self,board,e,data=None):
        p=e["payload"];t=p.get("host_ns",0)
        if t>self.clock()+1_000_000_000:raise ValueError("Source monotonic clock is incompatible")
        if e["kind"]=="raw_receipt":
            self.watermarks[board]=t
            if self.writer and self.start_ns<=t<self.end_ns:
                self.writer.raw_receipt(board,data,p,e["sha256"])
        if e["kind"] in ("reject","fault","peripheral_fault"):
            self.source_rejects[board]+=1
            if self.writer and self.start_ns<=t<self.end_ns:
                self.writer.fault(board+": "+p.get("reason",e["kind"]))
        if e["kind"]=="stop" and not self.done.is_set():
            self.source_errors[board]="Source collector stopped; do not record from a sealed source"
        for point in packets(board,e):
            self.buffers[point["sensor"]].append(point)
            if self.writer and self.start_ns<=point["host_ns"]<self.end_ns:
                self.writer.packet(point)

    def health(self,now):
        result={}
        for sid,buf in self.buffers.items():
            h=stream_quality(list(buf),now-5_000_000_000,now+1,sid)
            age=(now-buf[-1]["host_ns"])/1e9 if buf else None
            h.update(age_s=age,values=buf[-1]["values"] if buf and age<=.75 else None)
            if age is None or age>.75:
                h["valid"]=False;h["reasons"].append("Stale or missing")
            result[sid]=h
        return result

    def ready(self):
        return (all(self.caught_up.values()) and not self.source_errors
                and all(h["valid"] for h in self.health(self.clock()).values()))

    def configure(self,body):
        if self.config is not None:raise ValueError("Session identity/layout cannot change mid-run")
        if body.get("placement_confirmed") is not True:raise ValueError("Confirm fixed placement first")
        room=identifier(body["room"]);operator=identifier(body["operator"])
        people=body["participants"]
        if not isinstance(people,list) or not 1<=len(people)<=2 or len(set(people))!=len(people):
            raise ValueError("Enter one or two distinct anonymous participant IDs")
        for p in people:identifier(p)
        self.config=dict(room=room,operator=operator,participants=people,placement_confirmed=True)
        write_new(self.root/"setup.json",self.config)
        self.phase="IDLE"

    def next_trial(self):
        return self.order[self.next_index] if self.block<=3 else None

    def start(self,body):
        if self.phase not in ("IDLE","COMPLETE","ABORTED"):raise ValueError("Finish/review current trial first")
        if not self.config:raise ValueError("Confirm setup first")
        if not self.ready():raise ValueError("Wait for all five streams to be READY")
        activity=self.next_trial()
        if not activity:raise ValueError("Three blocks complete; start another session on a separate visit")
        title,duration,count,instruction=TRIALS[activity]
        if activity=="TWO_PEOPLE" and len(self.config["participants"])<2:
            raise ValueError("Two-person trial requires a second participant; use Skip, never substitute one person")
        notes=body.get("notes","")
        if not isinstance(notes,str) or len(notes)>2048:raise ValueError("Invalid notes")
        if activity=="ENVIRONMENT":
            count=body.get("environment_count")
            if type(count)is not int or count not in (0,1,2) or count>len(self.config["participants"]):
                raise ValueError("Declare actual human count during disturbance")
            if not notes.strip():raise ValueError("Describe the light/fan disturbance and who remains inside")
        people=self.config["participants"][:count] if count is not None else self.config["participants"][:1]
        attempt=1
        name=f"B{self.block:02}-{self.next_index+1:02}-{activity}"
        while (self.root/f"{name}-A{attempt:02}").exists():attempt+=1
        name=f"{name}-A{attempt:02}"
        self.start_ns=self.clock()+20_000_000_000
        self.end_ns=self.start_ns+duration*1_000_000_000
        self.pending=dict(recording=name,session=self.session,room=self.config["room"],
                          operator=self.config["operator"],participants=people,
                          activity=activity,count=count,notes=notes,duration_s=duration,
                          prep_s=20,guard_s=2,block=self.block,
                          static_label=activity if activity in CLASSES else None,
                          transition_timing="planned cues only; not measured crossing times",
                          start_ns=self.start_ns,end_ns=self.end_ns,instruction=instruction)
        self.writer=FiveRecorder(self.root/name,self.pending,self.source)
        self.phase="PREPARING"

    def abort(self,reason):
        if self.writer:
            self.writer.close(self.start_ns,self.end_ns,aborted=reason)
            self.completed.append(dict(recording=self.pending["recording"],status="ABORTED",reason=reason))
            self.writer=None
        self.phase="ABORTED"

    def tick(self):
        with self.lock:
            if self.closed:return
            now=self.clock()
            if self.phase in ("PREPARING","RECORDING","FINALIZING"):
                if self.source_errors or any(now-t>1_000_000_000 for t in self.watermarks.values()):
                    self.abort("Acquisition stale/disconnected; incomplete trial preserved")
                    return
                if now>=self.end_ns:
                    self.phase="FINALIZING"
                    if all(t>=self.end_ns for t in self.watermarks.values()):
                        quality=self.writer.close(self.start_ns,self.end_ns)
                        self.writer=None
                        inspect_trial(self.root/self.pending["recording"])
                        self.completed.append(dict(recording=self.pending["recording"],
                            activity=self.pending["activity"],quality=quality,status="AWAITING_REVIEW"))
                        self.phase="REVIEW"
                elif now>=self.start_ns:self.phase="RECORDING"

    def advance(self):
        self.next_index+=1
        if self.next_index==len(self.order):
            self.next_index=0;self.block+=1

    def action(self,action,body):
        with self.lock:
            if self.closed:raise ValueError("Studio closed")
            if action=="setup":self.configure(body)
            elif action=="next":self.start(body)
            elif action=="cancel":
                if not self.writer:raise ValueError("No active trial")
                self.abort("Operator cancelled")
            elif action=="review":
                if self.phase!="REVIEW":raise ValueError("No trial awaiting review")
                if type(body.get("followed"))is not bool:raise ValueError("Confirm or reject the protocol")
                trial=self.root/self.pending["recording"]
                write_new(trial/"review.json",dict(followed=body["followed"],host_ns=self.clock(),
                    operator=self.config["operator"],manifest_sha256=sha(trial/"manifest.json")))
                latest=self.completed[-1]
                accepted=body["followed"] and latest["quality"]["valid"]
                latest["status"]="ACCEPTED" if accepted else "EXCLUDED"
                if accepted:self.advance()
                self.phase="COMPLETE"
            elif action=="skip":
                if self.phase not in ("IDLE","COMPLETE","ABORTED"):raise ValueError("Cannot skip active/review trial")
                if not self.next_trial():raise ValueError("Protocol complete")
                self.completed.append(dict(activity=self.next_trial(),block=self.block,status="SKIPPED"))
                self.advance()
            else:raise ValueError("Unknown guided action")
            return self.state()

    def state(self):
        with self.lock:
            now=self.clock();health=self.health(now)
            remaining=((self.start_ns if self.phase=="PREPARING" else self.end_ns)-now)/1e9 if self.phase in ("PREPARING","RECORDING") else None
            cue=self.pending["instruction"] if self.pending else PLACEMENT
            if self.phase=="RECORDING" and self.pending["activity"]=="ENTRY_EXIT":
                elapsed=(now-self.start_ns)/1e9
                cue="STAY OUTSIDE" if elapsed<10 else "ENTER NOW" if elapsed<20 else "STAND STILL" if elapsed<30 else "EXIT NOW, THEN STAY OUTSIDE"
            # One period behind wall time permits causal latest-sample alignment.
            tick=(now//200_000_000-1)*200_000_000
            return dict(mode="LIVE",phase=self.phase,session=self.session,root=str(self.root),
                configured=self.config is not None,setup=self.config,placement=PLACEMENT,
                ready=self.ready(),sensors=health,source_errors=self.source_errors,
                source_rejects=self.source_rejects,source_caught_up=self.caught_up,
                aligned=aligned(self.buffers,tick),remaining_s=max(0,remaining) if remaining is not None else None,
                cue=cue,pending=self.pending,block=self.block,
                next_trial=dict(activity=self.next_trial(),title=TRIALS[self.next_trial()][0],
                    duration_s=TRIALS[self.next_trial()][1],instruction=TRIALS[self.next_trial()][3]) if self.next_trial() else None,
                completed=self.completed,decision=dict(label="UNKNOWN",confidence=None,
                    sensor_contributions=None,reason="No trained/validated five-stream model; do not infer count by summing radar targets"),
                training=dict(status="BLOCKED",reason="Need accepted real trials across >=5 independent sessions: 2 train, validation, calibration, held-out test. No random window split.",
                              available_static_classes=list(CLASSES),
                              event_and_disturbance="Collected as separate robustness/event experiments, not falsely labeled static occupancy"))

    def close(self):
        self.done.set()
        for t in self.threads:t.join(3)
        if any(t.is_alive() for t in self.threads):raise OSError("Source reader did not stop")
        with self.lock:
            if self.closed:return
            if self.writer:self.abort("Studio stopped")
            write_new(self.root/"run-manifest.json",dict(session=self.session,completed=self.completed,
                      source=self.source,source_errors=self.source_errors))
            self.closed=True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--session",default="P7-S01")
    parser.add_argument("--http-port",type=int,default=8773)
    args=parser.parse_args()
    app=GuidedFive(args.root,args.source,args.session)
    server=None;tick_stop=threading.Event()
    def ticking():
        while not tick_stop.wait(.05):
            try:app.tick()
            except Exception as exc:
                with app.lock:
                    app.source_errors["scheduler"]=str(exc)
                    if app.writer:app.abort("Scheduler failed: "+str(exc))
    def stop(*_):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    worker=threading.Thread(target=ticking,daemon=True)
    try:
        server=ThreadingHTTPServer(("127.0.0.1",args.http_port),
            handler(app,secrets.token_hex(24),Path(__file__).with_suffix(".html")))
        server.daemon_threads=True
        app.launch();worker.start()
        print(f"PHANTOM guided five-stream http://127.0.0.1:{args.http_port}",flush=True)
        server.serve_forever()
    except KeyboardInterrupt:pass
    finally:
        tick_stop.set()
        if worker.is_alive():worker.join(3)
        if server:server.server_close()
        app.close()


if __name__=="__main__":main()
