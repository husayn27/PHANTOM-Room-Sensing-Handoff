"""Guided five-stream studio attached read-only to the existing paired collector.

No serial ports, radio changes, or firmware writes. Source hash chains and raw
receipts are reused; completed trials are self-contained and independently sealed.
"""
import argparse
from collections import deque
import hashlib
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import signal
import threading
import time

from phantom_recording import ZERO, encode, identifier, sha, write_new, append_entry, read_chain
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
    def __init__(self, root, source, session="P7-S01", clock=time.monotonic_ns, resume=False, model=None):
        self.predictor=None
        if model is not None:
            from phantom_five_prelim import LivePredictor
            self.predictor=LivePredictor(model)
        self.prediction=self.prediction_error=None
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
        self.root.mkdir(parents=True,exist_ok=resume)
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
        self.retry_target=None
        self.revision=0
        self.control_previous=ZERO
        self.last_skip_ns=None
        if resume:
            self.restore()
        else:
            write_new(self.root/"run.json",dict(schema="phantom-guided-five-v1",session=self.session,
                      source=self.source,mode="LIVE",physical_sync_verified=False,
                      placement=PLACEMENT,protocol=TRIALS))
        self.control=(self.root/"control.jsonl").open("a")
        self.checkpoint("attached",source=self.source)

    def checkpoint(self, reason, **extra):
        payload=dict(reason=reason,host_ns=self.clock(),phase=self.phase,block=self.block,
                     next_index=self.next_index,pending=self.pending,completed=self.completed,
                     retry_target=self.retry_target,**extra)
        self.control_previous=append_entry(self.control,self.revision,self.control_previous,
                                          "progress",payload)
        self.control.flush();os.fsync(self.control.fileno())
        self.revision+=1

    def restore(self):
        """Restore protocol progress, never overwrite or relabel an old trial."""
        doc=json.loads((self.root/"run.json").read_text())
        if doc["schema"]!="phantom-guided-five-v1" or doc["session"]!=self.session:
            raise ValueError("Resume session identity mismatch")
        if (self.root/"setup.json").exists():
            self.config=json.loads((self.root/"setup.json").read_text())
            self.phase="IDLE"
        control=self.root/"control.jsonl"
        if control.exists():
            events=read_chain(control)
            if not events:raise ValueError("Empty progress journal")
            self.revision=len(events);self.control_previous=events[-1]["sha256"]
            p=events[-1]["payload"]
            for key in ("phase","block","next_index","pending","completed","retry_target"):
                setattr(self,key,p[key])
        else:
            # One-time migration of the original studio's sealed state.
            manifest=json.loads((self.root/"run-manifest.json").read_text())
            if manifest["session"]!=self.session:raise ValueError("Run manifest identity mismatch")
            self.completed=manifest["completed"]
            for item in self.completed:
                if item["status"] in ("ACCEPTED","SKIPPED"):
                    self.advance()
        for item in self.completed:
            if item.get("recording"):
                meta=json.loads((self.root/item["recording"]/"session.json").read_text())["metadata"]
                item.setdefault("block",meta["block"])
                item.setdefault("activity",meta["activity"])
            if item["status"]=="ACCEPTED":
                checked=inspect_trial(self.root/item["recording"])
                if (not checked["manifest"]["quality"]["valid"]
                        or not checked["review"] or checked["review"]["followed"] is not True):
                    raise ValueError("Accepted recording lacks valid quality/review")
        if self.phase in ("PREPARING","RECORDING","FINALIZING"):
            trial=self.root/self.pending["recording"]
            reason="Studio interrupted; incomplete attempt excluded, retry required"
            # Preserve even an unsealed crash capture exactly as found.
            marker=trial/"interruption.json"
            if not marker.exists():
                write_new(marker,dict(reason=reason,files={f.name:sha(f) for f in trial.iterdir() if f.is_file()}))
            self.completed.append(dict(recording=self.pending["recording"],activity=self.pending["activity"],
                                       block=self.pending["block"],status="ABORTED",reason=reason))
            self.phase="ABORTED"
        if self.phase=="REVIEW":
            trial=self.root/self.pending["recording"]
            checked=inspect_trial(trial)
            review=checked["review"]
            # A crash after writing review.json but before checkpointing is recoverable.
            if review:
                accepted=review["followed"] and checked["manifest"]["quality"]["valid"]
                self.completed[-1]["status"]="ACCEPTED" if accepted else "EXCLUDED"
                if accepted:self.advance()
                self.phase="COMPLETE"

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
            if self.writer and e["kind"] in ("fault","peripheral_fault") and t>=self.start_ns-20_000_000_000:
                self.abort(board+": "+p.get("reason",e["kind"]))
        if e["kind"] in ("segment","connection"):
            if self.writer and t>=self.start_ns-20_000_000_000:
                self.abort(board+": acquisition segment/connection changed")
            # Keep health history within the current segment, never blend epochs.
            if e["kind"]=="segment" or p.get("state")=="connected":
                for sid,buf in self.buffers.items():
                    if sid==board or (board=="radar2" and sid in ("csi1","accelerometer1","light1")):
                        buf.clear()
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
        self.checkpoint("setup")

    def next_trial(self):
        if self.retry_target:return self.order[self.retry_target["index"]]
        return self.order[self.next_index] if self.block<=3 else None

    def slot(self):
        return ((self.retry_target["block"],self.retry_target["index"])
                if self.retry_target else (self.block,self.next_index))

    def trial_key(self):
        block,index=self.slot()
        return f"B{block:02}-{index+1:02}-{self.next_trial()}" if self.next_trial() else None

    def retry_candidates(self):
        accepted={(x.get("block"),x.get("activity")) for x in self.completed if x["status"]=="ACCEPTED"}
        latest={}
        for i,x in enumerate(self.completed):
            key=(x.get("block"),x.get("activity"))
            if x["status"] in ("SKIPPED","EXCLUDED","ABORTED") and key not in accepted and all(key):
                latest[key]=dict(history_index=i,block=key[0],activity=key[1],status=x["status"])
        return list(latest.values())

    def start_reasons(self,health):
        reasons=[]
        if not self.config:reasons.append("Confirm sensor placement and session setup")
        if self.phase not in ("IDLE","COMPLETE","ABORTED"):reasons.append("Finish or review the current trial")
        if not self.next_trial():reasons.append("Protocol complete; select a missed trial to retry")
        if not all(self.caught_up.values()):reasons.append("Validating acquisition journals")
        reasons.extend(f"{b}: {error}" for b,error in self.source_errors.items())
        for sid,h in health.items():
            if not h["valid"]:reasons.append(sid+": "+"; ".join(h["reasons"]))
        if self.next_trial()=="TWO_PEOPLE" and self.config and len(self.config["participants"])<2:
            reasons.append("Two-person trial needs two declared participants; skip if unavailable")
        return reasons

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
        block,index=self.slot()
        name=f"B{block:02}-{index+1:02}-{activity}"
        while (self.root/f"{name}-A{attempt:02}").exists():attempt+=1
        name=f"{name}-A{attempt:02}"
        self.start_ns=self.clock()+20_000_000_000
        self.end_ns=self.start_ns+duration*1_000_000_000
        self.pending=dict(recording=name,session=self.session,room=self.config["room"],
                          operator=self.config["operator"],participants=people,
                          activity=activity,count=count,notes=notes,duration_s=duration,
                          prep_s=20,guard_s=2,block=block,
                          static_label=activity if activity in CLASSES else None,
                          transition_timing="planned cues only; not measured crossing times",
                          start_ns=self.start_ns,end_ns=self.end_ns,instruction=instruction)
        self.writer=FiveRecorder(self.root/name,self.pending,self.source)
        self.phase="PREPARING"
        self.checkpoint("start")

    def abort(self,reason):
        if self.writer:
            self.writer.close(self.start_ns,self.end_ns,aborted=reason)
            self.completed.append(dict(recording=self.pending["recording"],activity=self.pending["activity"],
                                       block=self.pending["block"],status="ABORTED",reason=reason))
            self.writer=None
        self.phase="ABORTED"
        self.checkpoint("abort")

    def tick(self):
        with self.lock:
            if self.closed:return
            now=self.clock()
            if self.phase in ("PREPARING","RECORDING","FINALIZING"):
                if self.source_errors or any(now-t>1_000_000_000 for t in self.watermarks.values()):
                    self.abort("Acquisition stale/disconnected; incomplete trial preserved")
                    return
                if now<self.end_ns and any(not buf or now-buf[-1]["host_ns"]>750_000_000
                                          or buf[-1]["values"] is None for buf in self.buffers.values()):
                    self.abort("Sensor stale/failed; attempt invalid, retry after recovery")
                    return
                if now>=self.end_ns:
                    self.phase="FINALIZING"
                    if all(t>=self.end_ns for t in self.watermarks.values()):
                        quality=self.writer.close(self.start_ns,self.end_ns)
                        self.writer=None
                        inspect_trial(self.root/self.pending["recording"])
                        self.completed.append(dict(recording=self.pending["recording"],
                            activity=self.pending["activity"],block=self.pending["block"],
                            quality=quality,status="AWAITING_REVIEW"))
                        self.phase="REVIEW"
                        self.checkpoint("review-required")
                elif now>=self.start_ns:self.phase="RECORDING"

    def advance(self):
        if self.retry_target:
            current=(self.retry_target["block"],self.retry_target["index"])==(self.block,self.next_index)
            self.retry_target=None
            if not current:return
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
                self.checkpoint("reviewed")
            elif action=="skip":
                if self.phase not in ("IDLE","COMPLETE","ABORTED"):raise ValueError("Cannot skip active/review trial")
                if not self.next_trial():raise ValueError("Protocol complete")
                if (body.get("confirmed") is not True or body.get("trial_key")!=self.trial_key()
                        or body.get("revision")!=self.revision):
                    raise ValueError("Confirm the displayed trial before skipping; stale/repeated request refused")
                if self.last_skip_ns is not None and self.clock()-self.last_skip_ns<2_000_000_000:
                    raise ValueError("Skip cooldown: check the next trial before skipping again")
                self.last_skip_ns=self.clock()
                self.completed.append(dict(activity=self.next_trial(),block=self.slot()[0],status="SKIPPED"))
                self.advance()
                self.pending=None
                self.checkpoint("skipped")
            elif action=="retry":
                if self.phase not in ("IDLE","COMPLETE","ABORTED"):raise ValueError("Finish/review current trial first")
                if body.get("revision")!=self.revision:raise ValueError("Stale retry selection")
                target=next((x for x in self.retry_candidates() if x["history_index"]==body.get("history_index")),None)
                if not target:raise ValueError("Select a skipped or failed trial, not an accepted recording")
                self.retry_target=dict(block=target["block"],index=self.order.index(target["activity"]))
                self.pending=None
                self.checkpoint("retry-selected")
            elif action=="resume":
                if self.phase not in ("IDLE","COMPLETE","ABORTED"):raise ValueError("Finish/review current trial first")
                self.retry_target=None;self.pending=None
                self.checkpoint("resume-normal-order")
            else:raise ValueError("Unknown guided action")
            return self.state()

    def predict_once(self):
        """Display-only preliminary inference; never alters recording, quality or labels."""
        if not self.predictor:return
        with self.lock:
            tick=(self.clock()//200_000_000-1)*200_000_000
            begin=tick-4_050_000_000
            points={s:[p for p in buf if p["host_ns"]>=begin] for s,buf in self.buffers.items()}
        try:
            result,error=self.predictor.predict(points,tick),None
        except Exception as exc:
            result,error=None,str(exc)
        with self.lock:
            self.prediction,self.prediction_error=result,error

    def decision(self,now):
        if not self.predictor:
            return dict(label="UNKNOWN",confidence=None,sensor_contributions=None,
                        reason="No trained/validated five-stream model; do not infer count by summing radar targets")
        info=self.predictor.info
        unknown=dict(info,label="UNKNOWN",occupancy="UNKNOWN",confidence=None,probabilities=None,
                     sensor_evidence=None,radar_agreement=None,sensor_contributions=None)
        if self.prediction_error:
            return dict(unknown,reason="Preliminary model error: "+self.prediction_error)
        p=self.prediction
        if p is None:
            return dict(unknown,reason="Waiting for the first 4 s window")
        age=(now-p["window_end_ns"])/1e9
        if age>3:
            return dict(unknown,reason=f"Prediction stale ({age:.1f} s old)")
        return dict(p,age_s=age)

    def state(self):
        with self.lock:
            now=self.clock();health=self.health(now)
            remaining=((self.start_ns if self.phase=="PREPARING" else self.end_ns)-now)/1e9 if self.phase in ("PREPARING","RECORDING") else None
            cue=(self.pending["instruction"] if self.pending and self.phase in
                 ("PREPARING","RECORDING","FINALIZING","REVIEW") else
                 TRIALS[self.next_trial()][3] if self.next_trial() else "Protocol complete")
            if self.phase=="RECORDING" and self.pending["activity"]=="ENTRY_EXIT":
                elapsed=(now-self.start_ns)/1e9
                cue="STAY OUTSIDE" if elapsed<10 else "ENTER NOW" if elapsed<20 else "STAND STILL" if elapsed<30 else "EXIT NOW, THEN STAY OUTSIDE"
            # One period behind wall time permits causal latest-sample alignment.
            tick=(now//200_000_000-1)*200_000_000
            return dict(mode="LIVE",phase=self.phase,session=self.session,root=str(self.root),
                configured=self.config is not None,setup=self.config,placement=PLACEMENT,
                start_disabled_reasons=self.start_reasons(health),trial_key=self.trial_key(),
                revision=self.revision,retry_candidates=self.retry_candidates(),retry_target=self.retry_target,
                ready=self.ready(),sensors=health,source_errors=self.source_errors,
                source_rejects=self.source_rejects,source_caught_up=self.caught_up,
                aligned=aligned(self.buffers,tick),remaining_s=max(0,remaining) if remaining is not None else None,
                cue=cue,pending=self.pending,block=self.block,
                next_trial=dict(activity=self.next_trial(),block=self.slot()[0],title=TRIALS[self.next_trial()][0],
                    duration_s=TRIALS[self.next_trial()][1],instruction=TRIALS[self.next_trial()][3]) if self.next_trial() else None,
                completed=self.completed,decision=self.decision(now),
                training=dict(status="BLOCKED",
                              preliminary=dict(loaded=True,status=self.predictor.info["status"],model=self.predictor.info["model"])
                              if self.predictor else dict(loaded=False),reason="Need accepted real trials across >=5 independent sessions: 2 train, validation, calibration, held-out test. No random window split.",
                              available_static_classes=list(CLASSES),
                              event_and_disturbance="Collected as separate robustness/event experiments, not falsely labeled static occupancy"))

    def close(self):
        self.done.set()
        for t in self.threads:t.join(3)
        if any(t.is_alive() for t in self.threads):raise OSError("Source reader did not stop")
        with self.lock:
            if self.closed:return
            if self.writer:self.abort("Studio stopped")
            self.checkpoint("closed")
            self.control.close()
            manifest=self.root/"run-manifest.json"
            if manifest.exists():manifest=self.root/f"run-manifest-{self.revision:06}.json"
            write_new(manifest,dict(session=self.session,completed=self.completed,
                      source=self.source,source_errors=self.source_errors))
            self.closed=True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--session",default="P7-S01")
    parser.add_argument("--http-port",type=int,default=8773)
    parser.add_argument("--resume",action="store_true",help="Verify and continue an existing recording visit")
    parser.add_argument("--model",type=Path,help="Preliminary within-session deployment folder; display only, not validated")
    args=parser.parse_args()
    app=GuidedFive(args.root,args.source,args.session,resume=args.resume,model=args.model)
    server=None;tick_stop=threading.Event()
    def ticking():
        while not tick_stop.wait(.05):
            try:app.tick()
            except Exception as exc:
                with app.lock:
                    app.source_errors["scheduler"]=str(exc)
                    if app.writer:app.abort("Scheduler failed: "+str(exc))
    def predicting():
        while not tick_stop.wait(1.):app.predict_once()
    def stop(*_):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop)
    worker=threading.Thread(target=ticking,daemon=True)
    predictor=threading.Thread(target=predicting,daemon=True)
    try:
        server=ThreadingHTTPServer(("127.0.0.1",args.http_port),
            handler(app,secrets.token_hex(24),Path(__file__).with_suffix(".html")))
        server.daemon_threads=True
        app.launch();worker.start()
        if app.predictor:predictor.start()
        print(f"PHANTOM guided five-stream http://127.0.0.1:{args.http_port}",flush=True)
        server.serve_forever()
    except KeyboardInterrupt:pass
    finally:
        tick_stop.set()
        if worker.is_alive():worker.join(3)
        if predictor.is_alive():predictor.join(3)
        if server:server.server_close()
        app.close()


if __name__=="__main__":main()
