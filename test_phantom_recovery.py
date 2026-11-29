"""Software-only recovery fixtures, never used as real training evidence."""
import csv
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from phantom_commission import Commission, inspect_run
from phantom_guided_five import GuidedFive
from phantom_hardware import CSI_HEADER, CSIParser
from phantom_pair import RX_MAC
from phantom_recording import read_chain, sha
from test_phantom_five import fake_source, point
from phantom_five import RATES, inspect_trial
from test_phantom_phase6 import VENDOR


def csi_line(seq, clock, channel=11):
    row = dict.fromkeys(CSI_HEADER, 0)
    row.update(type="CSI_DATA", id=seq, mac="1a:00:00:00:00:00", rssi=-60,
               channel=channel, sig_mode=1, len=256, local_timestamp=clock,
               data=json.dumps([1, 2]*128))
    text = io.StringIO()
    csv.writer(text).writerow([row[k] for k in CSI_HEADER])
    return text.getvalue().encode()


class RecoveryTests(unittest.TestCase):
    def parser(self):
        return CSIParser(dict(identity=RX_MAC, identity_method="operator-port-map",
                              csi_header=CSI_HEADER))

    def test_signed_clock_boundary_and_full_wrap(self):
        parser = self.parser()
        clocks = [2**31-1, -2**31, -1, 0, 1]
        got = [parser.feed(csi_line(i, t))[0][1]["device_us"] for i, t in enumerate(clocks)]
        self.assertEqual(got, [2**31-1, 2**31, 2**32-1, 2**32, 2**32+1])

    def test_invalid_clock_channel_and_reset_still_rejected(self):
        for clock, channel in [(-2**31-1, 11), (2**32, 11), (10, 6)]:
            with self.assertRaises(ValueError):
                self.parser().feed(csi_line(1, clock, channel))
        p = self.parser()
        p.feed(csi_line(4, 10000))
        with self.assertRaises(OSError):
            p.feed(csi_line(5, 100))

    def test_auto_reconnect_preserves_raw_and_segments(self):
        opens = []
        recovered = threading.Event()
        class Port:
            def __init__(self, **kwargs):
                self.payload = (b"PHANTOM_UART_V1,0,1000,"+VENDOR.hex().encode()+b"\n")
                self.number = len(opens)
                opens.append(self)
            def open(self):
                assert not self.dtr and not self.rts
            @property
            def in_waiting(self):
                return len(self.payload)
            def read(self, size):
                if self.payload:
                    data, self.payload = self.payload[:size], self.payload[size:]
                    return data
                if self.number == 0:
                    raise OSError("Temporary USB disconnection")
                recovered.set()
                c.done.wait(.01)
                return b""
            def close(self):
                pass
        with tempfile.TemporaryDirectory() as d:
            c = Commission(Path(d)/"run", "/dev/fake", Port, auto_reconnect=True)
            c.connect()
            try:
                self.assertTrue(recovered.wait(3))
                self.assertEqual(c.frames, 2)
                self.assertEqual(c.epoch, 2)
            finally:
                c.close()
            self.assertTrue(inspect_run(c.root)["verified"])
            events = read_chain(c.root/"events.jsonl")
            self.assertEqual([e["payload"]["epoch"] for e in events if e["kind"]=="packet"], [1, 2])
            self.assertEqual((c.root/"serial.bin").read_bytes().count(b"PHANTOM_UART_V1"), 2)

    def test_reset_restarts_parsers_but_identity_mismatch_blocks_retry(self):
        with tempfile.TemporaryDirectory() as d:
            c=Commission(Path(d)/"run","/dev/fake",auto_reconnect=True)
            calls=[]
            def receive():
                calls.append(c.epoch)
                c.decoder.feed(b"PHANTOM_UART_V1,0,1000,"+VENDOR.hex().encode()+b"\n")
                if len(calls)==1:
                    with self.assertRaises(OSError):
                        c.decoder.feed(b"PHANTOM_UART_V1,0,100,"+VENDOR.hex().encode()+b"\n")
                    c.last_error="Bridge reset"
                else:c.recovery_blocked=True
            with patch.object(c,"receive",side_effect=receive):
                c.connect();c.worker.join(3)
                self.assertEqual(calls,[1,2])
            c.close()
        class WrongBoard:
            def __init__(self,**kwargs):self.payload=b"PHANTOM_BRIDGE_V1,00:11:22:33:44:55\n"
            def open(self):pass
            @property
            def in_waiting(self):return len(self.payload)
            def read(self,size):
                data,self.payload=self.payload,b""
                return data
            def close(self):pass
        with tempfile.TemporaryDirectory() as d:
            c=Commission(Path(d)/"run","/dev/fake",WrongBoard,auto_reconnect=True)
            c.connect();c.worker.join(2)
            try:
                self.assertTrue(c.recovery_blocked)
                self.assertFalse(c.worker.is_alive())
                self.assertEqual(c.epoch,1)
            finally:c.close()


class StudioRecoveryTests(unittest.TestCase):
    def setup_app(self, p, now):
        app=GuidedFive(p/"run",fake_source(p/"source"),clock=lambda:now[0])
        app.configure(dict(room="R",operator="O",participants=["P"],placement_confirmed=True))
        return app

    def skip(self,app):
        body=dict(confirmed=True,trial_key=app.trial_key(),revision=app.revision)
        app.action("skip",body)
        return body

    def test_skip_requires_confirmation_and_duplicate_cannot_advance(self):
        with tempfile.TemporaryDirectory() as d:
            now=[100_000_000_000];app=self.setup_app(Path(d),now)
            try:
                with self.assertRaises(ValueError):app.action("skip",{})
                body=self.skip(app)
                self.assertEqual(app.next_trial(),"STATIONARY")
                with self.assertRaises(ValueError):app.action("skip",body)
                with self.assertRaises(ValueError):self.skip(app)
                self.assertEqual(len(app.completed),1)
                now[0]+=3_000_000_000
                self.skip(app)
                self.assertEqual(app.next_trial(),"WALKING")
            finally:app.close()

    def test_restart_and_retry_preserve_cursor_and_old_files(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);now=[100_000_000_000];app=self.setup_app(p,now)
            self.skip(app);app.close()
            old=sha(p/"run/run-manifest.json")
            app=GuidedFive(p/"run",p/"source",clock=lambda:now[0],resume=True)
            try:
                self.assertEqual(app.next_trial(),"STATIONARY")
                app.action("retry",dict(history_index=0,revision=app.revision))
                self.assertEqual(app.next_trial(),"EMPTY")
                self.assertEqual(app.next_index,1)
                app.ready=lambda:True
                app.start({})
                self.assertEqual(app.pending["recording"],"B01-01-EMPTY-A01")
                app.abort("Sensor reset")
                self.assertFalse(inspect_trial(app.root/app.pending["recording"])["manifest"]["quality"]["valid"])
                app.start({})
                self.assertEqual(app.pending["recording"],"B01-01-EMPTY-A02")
                start,end=app.start_ns,app.end_ns
                for sid,rate in RATES.items():
                    for i in range(int(rate*30)):app.writer.packet(point(sid,i,start+round(i/rate*1e9)))
                now[0]=end+1;app.watermarks=dict(radar1=end+1,radar2=end+1)
                app.tick();app.action("review",dict(followed=True))
                self.assertEqual(app.next_trial(),"STATIONARY")
                self.assertIsNone(app.retry_target)
                self.assertFalse(app.retry_candidates())
                with self.assertRaises(ValueError):
                    app.action("retry",dict(history_index=2,revision=app.revision))
            finally:app.close()
            self.assertEqual(sha(p/"run/run-manifest.json"),old)
            app=GuidedFive(p/"run",p/"source",clock=lambda:now[0],resume=True)
            try:
                self.assertEqual(app.next_trial(),"STATIONARY")
                self.assertEqual(sum(x["status"]=="ACCEPTED" for x in app.completed),1)
            finally:app.close()

    def test_failed_sensor_aborts_without_advancing_then_retries(self):
        with tempfile.TemporaryDirectory() as d:
            now=[100_000_000_000];app=self.setup_app(Path(d),now)
            try:
                app.ready=lambda:True
                app.start({})
                now[0]=app.start_ns+1_000_000_000
                app.watermarks={b:now[0] for b in app.watermarks}
                for sid in RATES:app.buffers[sid].append(point(sid,0,now[0]))
                app.buffers["csi1"].clear()
                app.tick()
                self.assertEqual(app.phase,"ABORTED")
                self.assertEqual(app.next_trial(),"EMPTY")
                self.assertIn("csi1",str(app.state()["start_disabled_reasons"]))
                self.assertFalse(inspect_trial(app.root/app.pending["recording"])["manifest"]["quality"]["valid"])
                app.start({})
                self.assertTrue(app.pending["recording"].endswith("A02"))
                app.abort("fixture")
                app.action("retry",dict(history_index=1,revision=app.revision))
                self.assertEqual(app.next_trial(),"EMPTY")
                app.advance()
                self.assertEqual(app.next_trial(),"STATIONARY")
            finally:app.close()

    def test_segment_during_preparation_aborts_and_clears_only_board(self):
        with tempfile.TemporaryDirectory() as d:
            now=[100_000_000_000];app=self.setup_app(Path(d),now)
            try:
                for sid in RATES:app.buffers[sid].append(point(sid,0,now[0]))
                app.ready=lambda:True;app.start({})
                e=dict(kind="segment",payload=dict(host_ns=now[0],epoch=2),sha256="b"*64,index=2)
                app.accept("radar2",e)
                self.assertEqual(app.phase,"ABORTED")
                self.assertEqual(len(app.buffers["radar1"]),1)
                self.assertTrue(all(not app.buffers[sid] for sid in RATES if sid!="radar1"))
            finally:app.close()

    def test_crash_unsealed_attempt_kept_invalid_and_retryable(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);now=[100_000_000_000];app=self.setup_app(p,now)
            app.ready=lambda:True;app.start({})
            trial=app.root/app.pending["recording"]
            # Simulate process death, not graceful cancellation.
            app.writer.file.close()
            for f in app.writer.raw.values():f.close()
            app.control.close()
            files={f.name:sha(f) for f in trial.iterdir()}
            resumed=GuidedFive(p/"run",p/"source",clock=lambda:now[0],resume=True)
            try:
                self.assertEqual(resumed.phase,"ABORTED")
                self.assertEqual(resumed.next_trial(),"EMPTY")
                self.assertTrue((trial/"interruption.json").exists())
                self.assertTrue(all(sha(trial/name)==digest for name,digest in files.items()))
                resumed.ready=lambda:True;resumed.start({})
                self.assertTrue(resumed.pending["recording"].endswith("A02"))
            finally:resumed.close()


if __name__ == "__main__":
    unittest.main()
