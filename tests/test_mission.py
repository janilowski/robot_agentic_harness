import hashlib
import json
import os
import sys
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from demo import main, run_trial
from world import World


class MissionTests(unittest.TestCase):
    def test_macos_windowed_cli_uses_mjpython(self):
        argv = ["demo.py", "--scene", "university", "--offline"]
        with patch("sys.platform", "darwin"), patch("sys.argv", argv), \
                patch.dict(os.environ, {"MJPYTHON_BIN": ""}), patch("demo.run_trial"), \
                patch("os.execv", side_effect=SystemExit) as launch:
            with self.assertRaises(SystemExit):
                main()
        launcher = Path(sys.executable).with_name("mjpython")
        launch.assert_called_once_with(launcher, [str(launcher), *argv])

    def test_offline_cli_defaults_to_a_repeatable_unscored_check(self):
        with patch("sys.argv", ["demo.py", "--offline", "--headless"]), \
                patch("demo.run_trial", return_value={"error": None}) as run, patch("builtins.print"):
            main()
        run.assert_called_once_with("Offline reactive instrument check.", 42, True, True, None, "arena", frames_dir=None)

    def test_invalid_report_path_stops_before_mission(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing" / "trial.json"
            with patch("sys.argv", ["demo.py", "--offline", "--headless", "--report", str(path)]), \
                    patch("demo.run_trial", return_value={"error": None}) as run, patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    main()
                run.assert_not_called()

    def test_late_write_failure_prints_full_report(self):
        result = {"error": None, "actions": [{"tool": "scan"}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reports" / "trial.json"
            path.parent.mkdir()
            path.write_text("previous report")

            def finish(*args, **kwargs):
                self.assertEqual(path.read_text(), "previous report")
                path.parent.rename(Path(tmp) / "moved")
                return result

            with patch("sys.argv", ["demo.py", "--offline", "--headless", "--report", str(path)]), \
                    patch("demo.run_trial", side_effect=finish), patch("sys.stdout", new_callable=StringIO) as out:
                with self.assertRaises(SystemExit) as failure:
                    main()
                self.assertTrue(failure.exception.code)
                self.assertEqual(json.loads(out.getvalue()), result)

    def test_scored_cli_archives_failed_run_without_explicit_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["demo.py", "--offline", "--headless", "--trial", "approach", "--history-dir", tmp]
            with patch("sys.argv", argv), patch("demo.World", side_effect=RuntimeError("test startup failure")), \
                    patch("sys.stdout"), patch("sys.stderr"), self.assertRaises(SystemExit):
                main()
            paths = list(Path(tmp).glob("*.json"))
            self.assertEqual(len(paths), 1)
            run = json.loads(paths[0].read_text())
            self.assertEqual(run["trial"], "approach")
            self.assertEqual(run["evaluation"]["failure_reasons"], ["run_error"])
            self.assertIn("test startup failure", run["error"])
            self.assertIn("source_sha256", run)

    def test_history_write_failure_preserves_requested_report(self):
        result = {"error": None, "actions": [{"tool": "observe"}], "evaluation": {"success": False}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "explicit.json"
            argv = ["demo.py", "--offline", "--trial", "survey", "--history-dir", tmp, "--report", str(path)]
            with patch("sys.argv", argv), patch("demo.run_trial", return_value=result), \
                    patch("demo.save_run", side_effect=OSError("disk full")), patch("sys.stdout", new_callable=StringIO) as out:
                with self.assertRaisesRegex(SystemExit, "Could not save benchmark history"):
                    main()
            self.assertEqual(json.loads(path.read_text()), result)
            self.assertEqual(json.loads(out.getvalue()), result)

    @patch.dict(os.environ, {"OPENAI_API_KEY": "test-key", "MJPYTHON_BIN": "mjpython"})
    def test_university_cli_defaults_to_exploration(self):
        with patch("sys.argv", ["demo.py", "--scene", "university", "--seed", "31"]), \
                patch("demo.run_trial", return_value={"error": None}) as run, patch("builtins.print"):
            main()
        run.assert_called_once_with("Explore the room and describe what you see.", 31, False, False, None, "university",
                                    frames_dir=None)

    def test_university_cannot_score_arena_targets(self):
        with patch("demo.start_agent") as start:
            report = run_trial("Count cylinders.", 42, offline=True, headless=True, trial="survey", scene="university")
        self.assertIn("--scene arena", report["error"])
        self.assertEqual(report["scene"], "university")
        self.assertFalse(report["evaluation"]["success"])
        start.assert_not_called()

    @patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"})
    def test_lab_trial_selects_university_and_rejects_an_explicit_arena(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["demo.py", "--trial", "patrol", "--headless", "--history-dir", tmp]
            with patch("sys.argv", argv), patch("demo.run_trial", return_value={"error": None}) as run, \
                    patch("demo.save_run"), patch("builtins.print"):
                main()
        self.assertEqual(run.call_args.args[-2:], ("patrol", "university"))
        with patch("demo.start_agent") as start:
            report = run_trial("Inspect.", 1, offline=False, headless=True, trial="inspection", scene="arena")
        self.assertIn("--scene university", report["error"])
        start.assert_not_called()

    @patch.dict(os.environ, {"OPENAI_API_KEY": ""})
    def test_isolated_offline_worker_uses_only_instruments(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = run_trial("Explore the room.", 42, offline=True, headless=True, frames_dir=Path(tmp))
            self.assertIsNone(report["error"])
            frames = sorted(Path(report["frames_dir"]).glob("*.jpg"))
            observations = [a["result"] for a in report["actions"] if a["tool"] == "observe"]
            for index, (frame, reading) in enumerate(zip(frames, observations, strict=True), start=1):
                self.assertEqual(frame.name, f"{index:03d}-{reading['camera_time_s']:.3f}s.jpg")
                self.assertEqual(hashlib.sha256(frame.read_bytes()).hexdigest(), reading["image_sha256"])
        self.assertFalse(report["claim"]["success"])
        self.assertEqual(report["usage"], {})
        actions = report["actions"]
        self.assertTrue(any(x["tool"] == "observe" for x in actions))
        self.assertTrue(any(x["tool"] in ("turn", "walk") for x in actions))
        self.assertTrue(all(x["result"]["time_s"] <= report["sim_seconds"] for x in actions))

    def test_private_state_is_unavailable_over_the_robot_link(self):
        world = World(20)
        self.addCleanup(world.close)
        for channel in ("pose", "world", "spectator", "seed", "evaluation", "depth", "segmentation", "_data"):
            with self.assertRaises(ValueError):
                world.exchange(channel, None)
        with self.assertRaises(ValueError):
            world.exchange("stereo", {"camera": "spectator"})
        with self.assertRaises(ValueError):
            world.exchange("step", [float("nan")] * 12)
