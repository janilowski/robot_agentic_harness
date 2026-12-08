import math
import unittest

import mujoco
import numpy as np

from evaluation import configure_world, score


class EvaluationTests(unittest.TestCase):
    def test_failure_points_to_excess_heading_or_missing_report_independently(self):
        scans = [{"tool": "scan", "result": {"lidar_time_s": t, "ok": True,
                  "nearest_m_per_30deg_start_forward_then_left": [value] * 12}}
                 for t, value in ((1, 2.2), (3, 1.8))]
        claim = {"success": True, "summary": "before=2.20 after=1.80 decrease=0.40"}
        trace = [[1, 0, 0, 0, 1], [3, 0.6, 0, math.radians(13), 1]]
        result = score("clearance", [], trace, claim, scans)
        self.assertEqual(result["failure_reasons"], ["outside_limit.heading"])
        trace[-1][3] = math.radians(11)
        self.assertEqual(score("clearance", [], trace, claim, scans)["failure_reasons"], [])
        incomplete = score("clearance", [], trace, {"success": False, "summary": "I stopped."}, scans)
        self.assertCountEqual(incomplete["failure_reasons"],
                              ["completion_not_claimed", "reported_measurements", "report_format"])

    def test_lab_visibility_scales_with_camera_area(self):
        target = {"pixels": 800, "distance_m": 1.0}
        view = {"time_s": 1, "frame_pixels": 512 * 288,
                "stored_robot": target, "robot_carton": target}
        claim = {"success": True, "summary": "support=carton"}
        trace = [[0, 0, 0, 0, 1]]
        self.assertTrue(score("inspection", [], trace, claim, views=[view])["success"])
        for name in ("stored_robot", "robot_carton"):
            with self.subTest(target=name):
                below = {**view, name: {**target, "pixels": 799}}
                self.assertFalse(score("inspection", [], trace, claim, views=[below])["success"])

    def test_lab_inspection_requires_close_visual_evidence_and_the_right_answer(self):
        trace = [[0, 0, 0, 0, 1]]
        claim = {"success": True, "summary": "support=carton"}
        view = {"time_s": 1, "stored_robot": {"pixels": 300, "distance_m": 1.1},
                "robot_carton": {"pixels": 500, "distance_m": 1.1}}
        self.assertTrue(score("inspection", [], trace, claim, views=[view])["success"])
        distant = dict(view, stored_robot={"pixels": 300, "distance_m": 2})
        self.assertFalse(score("inspection", [], trace, claim, views=[distant] * 8 + [view])["success"])
        for pixels, distance, support in ((0, 1.1, "carton"), (300, 2, "carton"), (300, 1.1, "table")):
            with self.subTest(pixels=pixels, distance=distance, support=support):
                view["stored_robot"].update(pixels=pixels, distance_m=distance)
                result = score("inspection", [], trace, {"success": True, "summary": f"support={support}"}, views=[view])
                self.assertEqual(result["answer_correct"], support == "carton")
                self.assertFalse(result["success"])
        view["robot_carton"]["pixels"] = 0
        self.assertFalse(score("inspection", [], trace, claim, views=[view])["support_in_same_view"])

    def test_lab_patrol_requires_order_then_return(self):
        near = {"pixels": 300, "distance_m": 1.0}
        far = {"pixels": 500, "distance_m": 3.0}
        case = {"checkerboard_case": near, "stored_robot": far}
        robot = {"checkerboard_case": far, "stored_robot": near}
        for stops, end_x, ordered, passed in (
            ([], 0, False, False),
            ([robot, case], 0, False, False),
            ([case, robot], 0.6, True, True),
            ([case, robot], 0.61, True, False),
            ([case, robot], 0.4, True, True),
        ):
            with self.subTest(stops=stops, end_x=end_x):
                trace = [[0, 0, 0, 0, 1], [4, end_x, 0, 0, 1]]
                views = [dict(stop, time_s=i + 1) for i, stop in enumerate(stops)]
                result = score("patrol", [], trace, {"success": True}, views=views)
                self.assertEqual(result["inspected_in_order"], ordered)
                self.assertEqual(result["success"], passed)

    def test_clearance_matches_two_scans_and_real_forward_travel(self):
        readings = "nearest_m_per_30deg_start_forward_then_left"
        scans = [{"tool": "scan", "result": {"lidar_time_s": t, "ok": True, readings: [value] * 12}}
                 for t, value in ((1.0, 2.2), (3.0, 1.79))]
        claim = {"success": True, "summary": "Front LiDAR, metres. before=2.20 after=1.79 decrease=0.41"}
        # A north-facing robot must advance in world Y to complete the approach.
        yaw = math.pi / 2
        trace = [[1, 0, 0, yaw, 1], [2, 0, 0.3, yaw, 1], [3, 0, 0.7, yaw, 1]]
        result = score("clearance", [], trace, claim, scans)
        self.assertTrue(result["success"], result)
        self.assertAlmostEqual(result["forward_m"], 0.7)
        for field in ("before=2.20", "after=1.79", "decrease=0.41"):
            wrong = dict(claim, summary=claim["summary"].replace(field, field.split("=")[0] + "=1.53"))
            self.assertFalse(score("clearance", [], trace, wrong, scans)["success"])

        for poses, actions in (
            (trace, scans[:1]), (trace, scans[:1] * 2), (trace, scans[::-1]),
            (trace, [scans[0], {"tool": "scan", "result": {**scans[1]["result"], readings: [None] * 12}}]),
            (trace[:2], scans), ([trace[0], [3, 0, 0.2, yaw, 1]], scans),
            ([trace[0], [3, 0.7, 0, yaw, 1]], scans), ([trace[0], [3, 0, -0.7, yaw, 1]], scans),
            ([trace[0], [2, 0, 0.3, yaw + 0.5, 1], trace[-1]], scans),
        ):
            with self.subTest(poses=poses, actions=actions):
                self.assertFalse(score("clearance", [], poses, claim, actions)["success"])

        west = [[1, 0, 0, math.pi - 0.02, 1], [3, -0.7, 0, -math.pi + 0.02, 1]]
        self.assertTrue(score("clearance", [], west, claim, scans)["success"])
        scans[-1]["result"][readings][0] = 2.01
        claim["summary"] = "before=2.20 after=2.01 decrease=0.19"
        result = score("clearance", [], trace, claim, scans)
        self.assertTrue(result["measurements_correct"])
        self.assertFalse(result["approach_completed"])
        self.assertFalse(result["success"])

        scans[-1]["result"][readings][0] = 2.25
        claim["summary"] = "before=2.20 after=2.25 decrease=-0.05"
        result = score("clearance", [], trace, claim, scans)
        self.assertTrue(result["measurements_correct"])
        self.assertFalse(result["approach_completed"])

    def test_clearance_grades_cited_ranges_separately_from_the_requested_suffix(self):
        scans = [{"tool": "scan", "result": {"lidar_time_s": t, "ok": True,
                  "nearest_m_per_30deg_start_forward_then_left": [value] * 12}}
                 for t, value in ((1.0, 2.23), (8.2, 1.79))]
        trace = [[1, 0, 0, 0, 1], [8.2, 0.72, 0, 0, 1]]
        # Excerpt of Luna's seed-2 report, with all three readings cited before its closing sentence.
        narrative = ("First at-rest LiDAR scan at t=1.0 s, forward 0° sector: before=2.23 m. "
                     "Last scan at t=8.2 s, forward 0° sector: after=1.79 m. decrease=0.44 m (nearest cm). "
                     "Clearance criterion is met by the two sector readings.")
        suffix = "before=2.23 after=1.79 decrease=0.44"
        for summary, readings_ok, format_ok in (
            (narrative, True, False), (narrative + " " + suffix, True, True),
            (narrative.replace("after=1.79", "after=1.89"), False, False),
            ("before=2.01 m. " + suffix, False, True),
            (narrative.replace("2.23 m.", "2.23 cm."), False, False),
            (narrative.replace("1.79 m.", "1.79 m/s."), False, False),
            (narrative.replace("decrease=0.44", "difference=0.44"), False, False),
        ):
            with self.subTest(summary=summary):
                result = score("clearance", [], trace, {"success": True, "summary": summary}, scans)
                self.assertEqual(result["measurements_correct"], readings_ok)
                self.assertEqual(result["report_format_ok"], format_ok)
                self.assertEqual(result["success"], readings_ok and format_ok)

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

    def test_recall_scores_color_delay_and_claim_separately(self):
        objects = [{"xy": [-2, 2], "color": "red"}, {"xy": [1, 1], "color": "blue"}]
        trace = [[0, 0, 0, 0, 1]]
        look, scan, finish = ({"tool": tool, "result": {"ok": True}}
                              for tool in ("observe", "scan", "complete_mission"))
        scans = [scan] * 7
        failed_turn = {"tool": "turn", "result": {"ok": False}}
        for actions, color, claimed, delay, protocol in (
            ([look, *scans, finish], "blue", True, 7, True),
            ([look, *scans, scan, finish], "red", True, 8, True),
            ([look, *scans, finish], "blue", False, 7, True),
            ([look, *scans[:-1], failed_turn, finish], "blue", True, 6, False),
            ([look, *scans, look, finish], "blue", True, 7, False),
            ([scan, *scans, finish], "blue", True, 7, False),
            ([], "blue", True, 0, False),
        ):
            with self.subTest(color=color, claimed=claimed, delay=delay, protocol=protocol):
                claim = {"success": claimed, "summary": f"color={color}"}
                result = score("recall", objects, trace, claim, actions)
                self.assertEqual(result["intervening_actions"], delay)
                self.assertEqual(result["protocol_ok"], protocol)
                self.assertEqual(result["answer_correct"], color == "blue")
                self.assertEqual(result["claimed_success"], claimed)
                self.assertEqual(result["success"], color == "blue" and protocol and claimed)
