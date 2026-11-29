"""Local HTTP job plumbing with mocked serial/ML, never real model evidence."""
import contextlib
import io
import json
import subprocess
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch, MagicMock

import live_csi


class DashboardJobTests(unittest.TestCase):
    def test_disconnect_is_terminal_and_preserves_partial_raw_log(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
            root, ready, closed = Path(folder), threading.Event(), threading.Event()
            servers = []
            def server_factory(address, handler):
                server = ThreadingHTTPServer(address, handler)
                servers.append(server)
                ready.set()
                return server
            port = MagicMock()
            port.__enter__.return_value = port
            port.__exit__.side_effect = lambda *args: closed.set()
            port.readline.side_effect = [
                b'I (665) wifi:mode : sta (e0:8c:fe:e6:79:d0)\n',
                b'type,id,mac,rssi\n', OSError('simulated USB removal')]
            factory = stack.enter_context(patch.object(live_csi.serial, 'Serial', return_value=port))
            stack.enter_context(patch.object(live_csi, 'ThreadingHTTPServer', side_effect=server_factory))
            stack.enter_context(patch.object(live_csi.signal, 'signal'))
            stack.enter_context(patch.object(live_csi, 'Path', side_effect=lambda v:
                                             root/'live_csi.py' if v == live_csi.__file__ else Path(v)))
            stack.enter_context(patch('sys.argv', ['live_csi.py', '--port', 'mock',
                '--http-port', '0', '--output', str(root/'raw')]))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            worker = threading.Thread(target=live_csi.main)
            worker.start()
            self.assertTrue(ready.wait(5))
            try:
                self.assertTrue(closed.wait(5))
            finally:
                servers[0].shutdown()
                worker.join(5)
            self.assertFalse(worker.is_alive())
            self.assertEqual(factory.call_count, 1)  # no reconnect after read failure
            port.write.assert_not_called()
            summary = json.loads((root/'raw'/'summary.json').read_text())
            self.assertEqual(summary['recording_state'], 'partial')
            self.assertEqual(summary['receiver_mac_verified'], 'e0:8c:fe:e6:79:d0')
            self.assertIn('USB removal', summary['error'])
            self.assertIn('wifi:mode', (root/'raw'/'serial.txt').read_text())
            self.assertIn('stream_failed', (root/'raw'/'events.jsonl').read_text())

    def test_training_job_success_failure_and_guards(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
            root = Path(folder)
            ready = threading.Event()
            servers = []

            def server_factory(address, handler):
                server = ThreadingHTTPServer(address, handler)
                servers.append(server)
                ready.set()
                return server

            def local_path(value):
                return root/'live_csi.py' if value == live_csi.__file__ else Path(value)

            bundle = {'model': None, 'classes': ['EMPTY', 'PERSON_WALKING'], 'uses_reference': False,
                      'window_s': 4, 'task': 'walk-vs-empty', 'model_dir': str(root/'models'/'fake'),
                      'train_sessions': ['A1', 'A2'], 'latest_evaluation': None}
            stack.enter_context(patch.object(live_csi, 'Path', side_effect=local_path))
            stack.enter_context(patch.object(live_csi, 'ThreadingHTTPServer', side_effect=server_factory))
            stack.enter_context(patch.object(live_csi.signal, 'signal'))
            stack.enter_context(patch.object(live_csi.serial, 'Serial', side_effect=OSError('Mock radio unavailable')))
            run = stack.enter_context(patch.object(live_csi.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0)))
            stack.enter_context(patch('csi_live_model.load_bundle', return_value=bundle))
            stack.enter_context(patch('sys.argv', ['live_csi.py', '--port', 'mock', '--http-port', '0',
                                                   '--output', str(root/'raw')]))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            worker = threading.Thread(target=live_csi.main)
            worker.start()
            self.assertTrue(ready.wait(5))
            base = f'http://127.0.0.1:{servers[0].server_address[1]}'

            def request(path, data=None):
                body = json.dumps(data).encode() if data is not None else None
                with urllib.request.urlopen(urllib.request.Request(base+path, body, {'Content-Type': 'application/json'}), timeout=5) as response:
                    return json.load(response)

            def finished():
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    job = request('/state')['ml_job']
                    if job['status'] != 'running':
                        return job
                    threading.Event().wait(.01)
                self.fail('ML job failed to finish')

            try:
                self.assertEqual(request('/state')['model_status'], 'MODEL NOT TRAINED')
                with self.assertRaises(urllib.error.HTTPError) as denied:
                    request('/model/evaluate', {})
                self.assertEqual(denied.exception.code, 409)
                denied.exception.close()
                request('/model/train', {'task': 'walk-vs-empty'})
                job = finished()
                self.assertEqual(job['status'], 'completed')
                self.assertTrue(job['loaded'])
                self.assertEqual(request('/state')['model_status'], 'LOADED')
                run.return_value = subprocess.CompletedProcess([], 2)
                request('/model/train', {'task': 'walk-vs-empty'})
                job = finished()
                self.assertEqual(job['status'], 'failed')
                self.assertEqual(job['exit_code'], 2)
                events = [json.loads(line) for line in (root/'raw'/'events.jsonl').read_text().splitlines()]
                self.assertEqual(len([e for e in events if e['event'] == 'ml_job_finished']), 2)
                self.assertFalse((root/'models'/'fake').exists())
            finally:
                servers[0].shutdown()
                worker.join(5)
                self.assertFalse(worker.is_alive())
                summary = json.loads((root/'raw'/'summary.json').read_text())
                self.assertEqual(summary['recording_state'], 'partial')
                self.assertIsNone(summary['receiver_mac_verified'])
                self.assertEqual(summary['status'], 'Stopped')


if __name__ == '__main__':
    unittest.main()
