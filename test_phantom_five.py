"""Temporary software fixtures only; never written into the real dataset."""
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

from phantom_five import RATES, FiveRecorder, aligned, packets, stream_quality, inspect_trial
from phantom_guided_five import GuidedFive
from phantom_hardware import CSI_HEADER, CSIParser
from phantom_pair import RX_MAC, TX_MAC
from phantom_peripherals import PeripheralDecoder
from phantom_recording import write_new
from test_phantom_phase6 import VENDOR
from phantom_ld2410 import decode_frame


def point(sid,seq,ns):
    board="radar1" if sid=="radar1" else "radar2"
    common=dict(host_ns=ns,epoch=1)
    if sid.startswith("radar"):
        kind="packet";p=dict(common,host_frame_sequence=seq,bridge_receipt_us=ns//1000,
                             values=decode_frame(VENDOR),raw_hex=VENDOR.hex())
    elif sid=="csi1":
        row=dict.fromkeys(CSI_HEADER,0)
        row.update(type="CSI_DATA",id=seq,mac="1a:00:00:00:00:00",rssi=-60,channel=11,
                   sig_mode=1,len=256,local_timestamp=ns//1000,data=json.dumps([1,2]*128))
        text=io.StringIO();csv.writer(text).writerow([row[k] for k in CSI_HEADER])
        raw=text.getvalue().encode()
        decoder=CSIParser(dict(identity=RX_MAC,identity_method="operator-port-map",csi_header=CSI_HEADER))
        p=dict(decoder.feed(raw)[0][1],**common,raw_hex=raw.hex());kind="csi_packet"
    else:
        raw=f"PHANTOM_AUX_V1,{seq},{ns//1000},0,0,0,256,0,100\r\n".encode()
        p=dict(PeripheralDecoder().feed(raw),**common,raw_hex=raw.hex(),timing="fixture")
        kind="peripheral_packet"
    return next(p for p in packets(board,dict(kind=kind,payload=p,index=seq,sha256="a"*64)) if p["sensor"]==sid)


def fake_source(root):
    root.mkdir()
    write_new(root/"session.json",dict(schema="phantom-radar-pair-v1",clock_domain="TEST",
              peripherals_wiring_operator_confirmed=True,boards=[
                  dict(sensor="radar1",mac=TX_MAC),dict(sensor="radar2",mac=RX_MAC)]))
    for board,mac in [("radar1",TX_MAC),("radar2",RX_MAC)]:
        (root/board).mkdir()
        write_new(root/board/"session.json",dict(clock_domain="TEST",hardware=dict(bridge_mac=mac)))
    return root


class FiveTests(unittest.TestCase):
    def test_rate_loss_drift_and_stale_quality(self):
        start=100_000_000_000;end=start+30_000_000_000
        ps=[point("radar1",i,start+i*100_000_000) for i in range(300)]
        h=stream_quality(ps,start,end,"radar1")
        self.assertTrue(h["valid"]);self.assertAlmostEqual(h["rate_hz"],10.)
        self.assertAlmostEqual(h["device_host_drift_ppm"],0.)
        self.assertIsNone(h["exact_radar_loss"])
        self.assertFalse(stream_quality(ps[:20],start,end,"radar1")["valid"])
        ps[10]["sequence"]=ps[9]["sequence"]
        self.assertFalse(stream_quality(ps,start,end,"radar1")["valid"])

    def test_alignment_is_causal_bounded_and_no_zero_fill(self):
        ns=100_000_000_000
        data={s:[point(s,0,ns)] for s in RATES}
        self.assertTrue(aligned(data,ns+200_000_000)["valid"])
        self.assertFalse(aligned(data,ns+300_000_000)["valid"])
        data["light1"]=[point("light1",1,ns+1)]
        a=aligned(data,ns)
        self.assertFalse(a["valid"]);self.assertIsNone(a["values"]["light1"])
        self.assertFalse(a["physical_sync_verified"])

    def test_recording_integrity_raw_parity_and_review_binding(self):
        with tempfile.TemporaryDirectory() as d:
            r=FiveRecorder(Path(d)/"trial",dict(session="TEST"),dict(receiver_mac=RX_MAC))
            start=100_000_000_000;end=start+6_000_000_000
            for s,rate in RATES.items():
                for i in range(int(rate*6)):
                    r.packet(point(s,i,start+round(i/rate*1e9)))
            q=r.close(start,end)
            self.assertTrue(q["valid"])
            checked=inspect_trial(r.root);self.assertTrue(checked["verified"])
            with (r.root/"events.jsonl").open("a") as f:f.write("{}\n")
            with self.assertRaises(ValueError):inspect_trial(r.root)

    def test_cancel_never_produces_quality_approved_capture(self):
        with tempfile.TemporaryDirectory() as d:
            r=FiveRecorder(Path(d)/"trial",{},dict(receiver_mac=RX_MAC))
            q=r.close(100,200,aborted="operator")
            self.assertFalse(q["valid"])
            self.assertTrue(inspect_trial(r.root)["verified"])

    def test_source_identity_mismatch_is_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);source=fake_source(p/"source")
            doc=json.loads((source/"radar2/session.json").read_text())
            doc["clock_domain"]="wrong"
            (source/"radar2/session.json").write_text(json.dumps(doc))
            with self.assertRaises(ValueError):GuidedFive(p/"run",source)
            self.assertFalse((p/"run").exists())

    def test_setup_and_health_gate_prevent_accidental_recording(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);app=GuidedFive(p/"run",fake_source(p/"source"))
            try:
                with self.assertRaises(ValueError):app.start({})
                with self.assertRaises(ValueError):app.configure(dict(room="R",operator="O",participants=["P"]))
                app.configure(dict(room="R",operator="O",participants=["P"],placement_confirmed=True))
                with self.assertRaises(ValueError):app.start({})
                with self.assertRaises(ValueError):app.configure({})
                self.assertEqual(app.state()["decision"]["label"],"UNKNOWN")
                self.assertIsNone(app.state()["decision"]["confidence"])
                app.next_index=3
                app.ready=lambda:True
                with self.assertRaises(ValueError):app.start({})
                app.action("skip",dict(confirmed=True,trial_key=app.trial_key(),revision=app.revision))
                self.assertEqual(app.next_trial(),"ENTRY_EXIT")
            finally:app.close()

    def test_scheduler_strict_bounds_review_and_no_auto_ground_truth(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);now=[100_000_000_000]
            app=GuidedFive(p/"run",fake_source(p/"source"),clock=lambda:now[0])
            try:
                app.configure(dict(room="R",operator="O",participants=["P","Q"],placement_confirmed=True))
                app.ready=lambda:True
                app.start({})
                self.assertEqual(app.phase,"PREPARING")
                start,end=app.start_ns,app.end_ns
                self.assertEqual(start,now[0]+20_000_000_000)
                with self.assertRaises(ValueError):app.action("review",{"followed":True})
                for sid,rate in RATES.items():
                    for i in range(int(rate*30)):
                        app.writer.packet(point(sid,i,start+round(i/rate*1e9)))
                now[0]=end+1
                app.watermarks=dict(radar1=end-10,radar2=end-10)
                app.tick()
                self.assertEqual(app.phase,"FINALIZING")
                app.watermarks=dict(radar1=end+1,radar2=end+1)
                app.tick()
                self.assertEqual(app.phase,"REVIEW")
                app.action("review",dict(followed=False))
                self.assertEqual(app.next_trial(),"EMPTY")
                self.assertEqual(app.completed[-1]["status"],"EXCLUDED")
                self.assertFalse(inspect_trial(app.root/app.pending["recording"])["review"]["followed"])
            finally:app.close()

    def test_entry_exit_and_disturbance_not_static_occupancy_labels(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);app=GuidedFive(p/"run",fake_source(p/"source"))
            try:
                app.configure(dict(room="R",operator="O",participants=["P"],placement_confirmed=True))
                app.ready=lambda:True;app.next_index=4;app.start({})
                self.assertIsNone(app.pending["count"]);self.assertIsNone(app.pending["static_label"])
                app.abort("test")
                app.next_index=5
                with self.assertRaises(ValueError):app.start(dict(environment_count=1,notes=""))
                app.start(dict(environment_count=1,notes="One seated person; room light switch"))
                self.assertEqual(app.pending["count"],1)
                self.assertIsNone(app.pending["static_label"])
            finally:app.close()

    def test_preliminary_prediction_is_display_only_bounded_and_expires(self):
        class Fake:
            info=dict(status="PRELIMINARY_WITHIN_SESSION",model="fixture",caveat="fixture")
            fail=False
            def predict(self,points,tick):
                if self.fail:raise RuntimeError("fixture failure")
                self.oldest=min(p["host_ns"] for ps in points.values() for p in ps)
                return dict(self.info,label="WALKING",occupancy="OCCUPIED",confidence=.9,window_end_ns=tick)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);now=[200_000_000_000]
            app=GuidedFive(p/"run",fake_source(p/"source"),clock=lambda:now[0])
            try:
                self.assertEqual(app.state()["training"]["preliminary"],dict(loaded=False))
                app.predictor=fake=Fake()
                self.assertIn("Waiting",app.state()["decision"]["reason"])
                for sid,rate in RATES.items():
                    for i in range(int(rate*10)):
                        app.buffers[sid].append(point(sid,i,now[0]-10_000_000_000+round(i/rate*1e9)))
                app.predict_once()
                tick=(now[0]//200_000_000-1)*200_000_000
                self.assertGreaterEqual(fake.oldest,tick-4_050_000_000)
                decision=app.state()["decision"]
                self.assertEqual((decision["label"],decision["occupancy"]),("WALKING","OCCUPIED"))
                self.assertTrue(app.state()["training"]["preliminary"]["loaded"])
                self.assertEqual(app.state()["training"]["status"],"BLOCKED")
                now[0]+=3_500_000_000
                self.assertIn("stale",app.state()["decision"]["reason"])
                self.assertIsNone(app.state()["decision"]["confidence"])
                fake.fail=True;app.predict_once()
                self.assertIn("fixture failure",app.state()["decision"]["reason"])
                self.assertEqual(app.source_errors,{})
            finally:app.close()


if __name__=="__main__":unittest.main()
