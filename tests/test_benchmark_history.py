import io
import json
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import benchmark_history as history


class BenchmarkHistoryTests(unittest.TestCase):
    def test_revision_identifies_changes_to_dirty_runtime_inputs(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(history, "ROOT", Path(tmp)):
            root = Path(tmp)
            code = root / "odometry.py"
            code.write_text("version = 1")
            first = history.run_metadata()
            self.assertIsNone(first["commit"])
            self.assertIsNotNone(datetime.fromisoformat(first["started_at"]).utcoffset())
            self.assertEqual(len(first["source_sha256"]), 64)

            subprocess.run(["git", "init", "-q", tmp], check=True)
            subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.com",
                            "commit", "-qm", "Start", "--allow-empty"], cwd=root, check=True)
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
            (root / ".env").write_text("EXAMPLE=ignored")
            output = root / "experiments" / "history"
            output.mkdir(parents=True)
            (output / "run.json").write_text("{}")
            second = history.run_metadata()
            self.assertEqual(second["commit"], commit)
            self.assertEqual(second["source_sha256"], first["source_sha256"])
            code.write_text("version = 2")
            third = history.run_metadata()
            self.assertEqual(third["commit"], commit)
            self.assertNotEqual(third["source_sha256"], second["source_sha256"])
            model = root / "assets" / "policy" / "policy.onnx"
            model.parent.mkdir(parents=True)
            model.write_bytes(b"new model")
            self.assertNotEqual(history.run_metadata()["source_sha256"], third["source_sha256"])

    def test_concurrent_saves_keep_every_report_and_ignore_incomplete_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "history"
            report = {"started_at": "2026-12-08T10:00:00+00:00", "trial": "recall", "value": 1}
            with ThreadPoolExecutor(max_workers=4) as pool:
                paths = list(pool.map(lambda _: history.save_run(target, report), range(12)))
            self.assertEqual(len(set(paths)), 12)
            self.assertEqual(set(target.glob("*.json")), set(paths))
            self.assertTrue(all(json.loads(p.read_bytes()) == report for p in paths))
            with self.assertRaises(ValueError):
                history.save_run(target, {**report, "value": float("nan")})
            self.assertEqual(set(target.iterdir()), set(paths))

    def test_table_compares_matched_measurements_in_chronological_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            metric = {"unit": "deg", "target": 10, "tolerance": 2, "direction": "max",
                      "value": 13, "deviation": 3, "excess": 1}
            base = {"trial": "clearance", "scene": "university", "seed": 2, "mode": "offline",
                    "started_at": "2026-12-08T10:00:00+00:00", "commit": "a" * 40, "source_sha256": "1" * 64,
                    "evaluation": {"metrics": {"heading": metric}, "success": False, "failure_reasons": ["heading"]}}
            later = {**base, "started_at": "2026-12-08T12:00:00+00:00", "source_sha256": "2" * 64,
                     "evaluation": {"metrics": {"heading": {**metric, "value": 11, "deviation": 1, "excess": 0}},
                                    "success": True, "failure_reasons": []}}
            history.save_run(directory, later)
            history.save_run(directory, base)
            history.save_run(directory, {**later, "started_at": "2026-12-08T11:00:00+00:00", "seed": 3})
            history.save_run(directory, {**later, "started_at": "2026-12-08T11:00:00+00:00",
                                         "evaluation": {"metrics": {"heading": {**metric, "target": 20,
                                                                                 "deviation": -7}}, "success": True}})
            history.save_run(directory, {**later, "started_at": "2026-12-08T13:00:00+00:00",
                                         "evaluation": {"success": False}, "error": "Simulation unavailable"})
            # A user can also request a separate --report in the same directory.
            (directory / "explicit-report.json").write_text(json.dumps(base))
            argv = ["benchmark_history.py", "clearance", "--seed", "2", "--mode", "offline", "--directory", tmp]
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()) as output:
                history.main()
            lines = output.getvalue().splitlines()
            self.assertEqual(len(lines), 5)
            self.assertIn("10:00:00", lines[1])
            self.assertIn("1111111", lines[1])
            self.assertIn("2222222", lines[3])
            self.assertIn("-2", lines[3].split("\t"))
            self.assertIn("Simulation unavailable", lines[4])
