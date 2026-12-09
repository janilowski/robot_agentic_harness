import math
import unittest

from evaluation import score


class MetricTests(unittest.TestCase):
    def test_numeric_margin_reports_exact_reasons_and_missing_evidence(self):
        ranges = "nearest_m_per_30deg_start_forward_then_left"
        scans = [{"tool": "scan", "result": {"lidar_time_s": t, "ok": True, ranges: [r] * 12}}
                 for t, r in ((0, 2), (1, 1.73))]
        claim = {"success": True, "summary": "before=2.00 after=1.73 decrease=0.27"}
        trace = [[0, 0, 0, 0, 1], [1, 0.6, 0, math.radians(13), 1]]
        result = score("clearance", [], trace, claim, scans)
        heading = result["metrics"]["heading"]
        self.assertAlmostEqual(heading["value"], 13)
        self.assertEqual((heading["direction"], heading["unit"], heading["target"], heading["tolerance"]),
                         ("max", "deg", 10, 2))
        self.assertEqual((heading["deviation"], heading["excess"]), (3, 1))
        self.assertEqual(result["metrics"]["travel"]["deviation"], -0.10)
        self.assertEqual(result["metrics"]["decrease"]["deviation"], 0.03)
        self.assertEqual(result["metrics"]["decrease"]["excess"], 0)
        self.assertFalse(result["success"])
        missing = score("clearance", [], trace, claim, scans[:1])["metrics"]["heading"]
        self.assertEqual([missing[k] for k in ("value", "deviation", "excess")], [None] * 3)

    def test_landmark_distances_use_visible_frames_and_patrol_order(self):
        def image(time_s, case, robot, carton):
            return {"time_s": time_s, "checkerboard_case": {"distance_m": case, "pixels": 300},
                    "stored_robot": {"distance_m": robot, "pixels": 300},
                    "robot_carton": {"distance_m": 1.0, "pixels": carton}}

        views = [image(1, 2.4, 1.0, 0), image(2, 1.9, 1.31, 300)]
        trace = [[0, 0, 0, 0, 1], [2, 0.5004, 0, 0, 1]]
        inspection = score("inspection", [], trace, {"success": True, "summary": "support=carton"}, views=views)
        self.assertEqual(inspection["metrics"]["photo"]["times_s"], [2])
        self.assertEqual(inspection["metrics"]["photo"]["excess"], 0.01)
        patrol = score("patrol", [], trace, {"success": True}, views=views)["metrics"]
        self.assertEqual([patrol[k]["value"] for k in ("case", "robot", "return")], [1.9, 1.0, 0.5004])
        self.assertEqual([patrol[k]["value"] for k in ("ordered_case", "ordered_robot")], [2.4, 1.31])
        self.assertEqual(patrol["ordered_case"]["times_s"], [1])
        self.assertEqual(patrol["ordered_robot"]["times_s"], [2])

    def test_parallax_uses_one_pair_and_continuous_error_within_the_same_grade(self):
        def view(time_s, radius, angle_deg):
            angle = math.radians(angle_deg)
            return {"time_s": time_s, "base_xy": [radius * math.cos(angle), radius * math.sin(angle)],
                    "checkerboard_case": {"pixels": 300, "distance_m": radius}}

        views = [view(1, 2, 0), view(2, 2, 8), view(3, 2, 16)]
        best = score("parallax", [], [[0, 0, 0, 0, 1]], {"success": True}, views=views)["metrics"]
        self.assertEqual(best["angle"]["times_s"], [1, 3])
        self.assertEqual(best["baseline"]["times_s"], best["angle"]["times_s"])
        self.assertAlmostEqual(best["baseline"]["value"], 4 * math.sin(math.radians(8)))
        self.assertEqual(best["angle"]["excess"], 2)
        missing = score("parallax", [], [], None, views=views[:1])["metrics"]
        self.assertIsNone(missing["baseline"]["value"])
        self.assertIsNone(missing["angle"]["excess"])

    def test_numeric_answers_and_recall_action_count(self):
        objects = [{"xy": [1, 0], "color": "blue", "shape": "cylinder"}]
        trace = [[0, 0, 0, 0, 1]]
        for answer, difference in (("count=0", 1), ("count=2", 1), ("unknown", None)):
            result = score("survey", objects, trace, {"success": True, "summary": answer})
            self.assertEqual(result["metrics"]["count"]["excess"], difference)
        recall = score("recall", objects, trace, None)["metrics"]["intervening_actions"]
        self.assertEqual((recall["value"], recall["deviation"], recall["excess"]), (0, 7, 7))
        box = [{"xy": [1.1004, 0], "color": "red", "shape": "box"}]
        metric = score("approach", box, trace, {"success": True, "summary": "shape=box"})["metrics"]["target"]
        self.assertEqual((metric["value"], metric["deviation"], metric["excess"]), (1.1004, 0.1004, 0.0004))
