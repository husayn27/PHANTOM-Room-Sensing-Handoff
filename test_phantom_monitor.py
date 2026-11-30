import json
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest

from phantom_monitor import (classify, decide, dir_size_bytes, parse_ps,
                             COLLECTOR_TOKEN, STUDIO_TOKEN, main)

GIB = 2**30

PS_SAMPLE = """\
  101  12.2  90000 python -u phantom_pair.py serve --out /tmp/acq
  202  48.5 250000 python -u phantom_app.py --port 8777
  303   0.1   5000 /usr/sbin/syslogd
bad line
"""


class ParseTests(unittest.TestCase):
    def test_parse_ps_skips_malformed(self):
        procs = parse_ps(PS_SAMPLE)
        self.assertEqual(len(procs), 3)
        self.assertEqual(procs[0], dict(pid=101, cpu_pct=12.2, rss_kb=90000,
                                        command="python -u phantom_pair.py serve --out /tmp/acq"))

    def test_classify_splits_collector_and_studio(self):
        collectors, studios = classify(parse_ps(PS_SAMPLE))
        self.assertEqual([p["pid"] for p in collectors], [101])
        self.assertEqual([p["pid"] for p in studios], [202])
        self.assertNotIn(STUDIO_TOKEN, collectors[0]["command"])


class DecideTests(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(decide(10*GIB, 8*GIB, 2*GIB, False), "ok")
        self.assertEqual(decide(8*GIB, 8*GIB, 2*GIB, False), "ok")  # boundary inclusive
        self.assertEqual(decide(7.9*GIB, 8*GIB, 2*GIB, False), "warn")
        self.assertEqual(decide(1.9*GIB, 8*GIB, 2*GIB, False), "stop")
        self.assertEqual(decide(1.9*GIB, 8*GIB, 2*GIB, True), "stopped")

    def test_stop_is_terminal(self):
        self.assertEqual(decide(100*GIB, 8*GIB, 2*GIB, True), "stopped")

    def test_budget_pauses_before_emergency_and_after_warn(self):
        # Budget fires on dir size even with plenty of disk free...
        self.assertEqual(decide(100*GIB, 8*GIB, 2*GIB, False,
                                dir_sizes=[6*GIB], budget_bytes=6*GIB), "budget")
        # ...but not below the budget...
        self.assertEqual(decide(100*GIB, 8*GIB, 2*GIB, False,
                                dir_sizes=[5*GIB], budget_bytes=6*GIB), "ok")
        # ...the emergency floor still wins over the budget...
        self.assertEqual(decide(1*GIB, 8*GIB, 2*GIB, False,
                                dir_sizes=[60*GIB], budget_bytes=6*GIB), "stop")
        # ...and warn still precedes budget when the budget is larger.
        self.assertEqual(decide(7*GIB, 8*GIB, 2*GIB, False,
                                dir_sizes=[3*GIB], budget_bytes=6*GIB), "warn")
        # No budget configured: identical legacy behavior.
        self.assertEqual(decide(100*GIB, 8*GIB, 2*GIB, False,
                                dir_sizes=[60*GIB], budget_bytes=None), "ok")


class DirSizeTests(unittest.TestCase):
    def test_counts_files_and_tolerates_missing(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/"a.jsonl").write_bytes(b"x"*100)
            (Path(d)/"sub").mkdir()
            (Path(d)/"sub"/"b.jsonl").write_bytes(b"y"*50)
            self.assertEqual(dir_size_bytes(d), 150)
        self.assertEqual(dir_size_bytes("/nonexistent-phantom-path"), 0)


class CliTests(unittest.TestCase):
    def test_once_writes_jsonl_and_refuses_inverted_thresholds(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d)/"monitor.jsonl"
            rc = main(["--dir", d, "--log", str(log), "--once",
                       "--warn-gib", "0", "--stop-gib", "-1"])
            self.assertEqual(rc, 0)
            rec = json.loads(log.read_text().strip())
            self.assertEqual(rec["status"], "ok")
            self.assertIn("disk_free_bytes", rec)
            self.assertIn(str(Path(d)), rec["dirs"])
            with self.assertRaises(SystemExit):
                main(["--log", str(log), "--once", "--warn-gib", "1", "--stop-gib", "2"])


if __name__ == "__main__":
    unittest.main()
