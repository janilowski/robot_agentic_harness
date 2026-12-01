import math
import unittest

import mujoco
import numpy as np

from evaluation import configure_world, score


class EvaluationTests(unittest.TestCase):
    def test_seed_varies_layout_and_keeps_start_and_objects_clear(self):
        layouts = []
        overlapping_bearings = 0
        for seed in range(24):
            spec = mujoco.MjSpec()
            layout = configure_world(spec, np.random.default_rng(seed))
            self.assertEqual(len(layout) + 4, len(spec.geoms))
            self.assertEqual(len(layout), len({obj["color"] for obj in layout}))
            self.assertIn("red", {obj["color"] for obj in layout})
            for index, obj in enumerate(layout):
                self.assertGreater(math.hypot(*obj["xy"]) - obj["radius_m"], 1.0)
                for other in layout[:index]:
                    self.assertGreater(math.dist(obj["xy"], other["xy"]), obj["radius_m"] + other["radius_m"])
                    a, b = np.array(obj["xy"]), np.array(other["xy"])
                    angle = math.acos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))
                    overlapping_bearings += angle < math.asin(obj["radius_m"] / np.linalg.norm(a))
            self.assertTrue(all(abs(obj["xy"][0]) + obj["radius_m"] < spec.geom("wall_0").pos[0]
                                for obj in layout))
            layouts.append(layout)
        self.assertGreater(overlapping_bearings, 0)  # Some objects can hide others.
        self.assertEqual(layouts[0], configure_world(mujoco.MjSpec(), np.random.default_rng(0)))
        self.assertEqual({3, 4, 5}, {len(layout) for layout in layouts})
        self.assertEqual({"box", "sphere", "cylinder"},
                         {obj["shape"] for layout in layouts for obj in layout if obj["color"] == "red"})

    def test_approach_requires_correct_report_and_terminal_pose(self):
        objects = [{"color": "red", "shape": "box", "xy": [2, 0]}]
        trace = [[0, 0, 0, 0, 1], [1, 1.5, 0, 0, 1]]
        claim = {"success": True, "summary": "Inspected. shape=box"}
        self.assertTrue(score("approach", objects, trace, claim)["success"])
        for bad in (None, {"success": False, "summary": "shape=box"},
                    {"success": True, "summary": "shape=cylinder"}):
            self.assertFalse(score("approach", objects, trace, bad)["success"])
        trace.append([2, 0, 0, 0, 1])
        result = score("approach", objects, trace, claim)
        self.assertFalse(result["success"])
        self.assertEqual(3.0, result["distance_walked_m"])

    def test_survey_uses_private_count_and_records_falls(self):
        objects = [{"shape": shape} for shape in ("cylinder", "sphere", "cylinder")]
        trace = [[0, 0, 0, 0, 1], [1, 0, 0, 1, 1]]
        claim = {"success": True, "summary": "I checked twice. count=2."}
        self.assertTrue(score("survey", objects, trace, claim)["success"])
        self.assertFalse(score("survey", objects, [], claim)["success"])
        trace[0][4] = -1
        self.assertFalse(score("survey", objects, trace, claim)["success"])
