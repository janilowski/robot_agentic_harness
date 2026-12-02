import os
import sys
import unittest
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
        run.assert_called_once_with("Offline reactive instrument check.", 42, True, True, None, "arena")

    @patch.dict(os.environ, {"OPENAI_API_KEY": "test-key", "MJPYTHON_BIN": "mjpython"})
    def test_university_cli_defaults_to_exploration(self):
        with patch("sys.argv", ["demo.py", "--scene", "university", "--seed", "31"]), \
                patch("demo.run_trial", return_value={"error": None}) as run, patch("builtins.print"):
            main()
        run.assert_called_once_with("Explore the room and describe what you see.", 31, False, False, None, "university")

    def test_university_cannot_score_arena_targets(self):
        with patch("demo.start_agent") as start:
            report = run_trial("Count cylinders.", 42, offline=True, headless=True, trial="survey", scene="university")
        self.assertIn("--scene arena", report["error"])
        self.assertEqual(report["scene"], "university")
        self.assertFalse(report["evaluation"]["success"])
        start.assert_not_called()

    @patch.dict(os.environ, {"OPENAI_API_KEY": ""})
    def test_isolated_offline_worker_uses_only_instruments(self):
        report = run_trial("Explore the room.", 42, offline=True, headless=True)
        self.assertIsNone(report["error"])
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
