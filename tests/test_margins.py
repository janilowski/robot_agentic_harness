import math
import unittest

from evaluation import score


class MarginTests(unittest.TestCase):
    def test_approach_reports_both_edges_of_the_distance_band(self):
        red = {"xy": [0, 0], "color": "red", "shape": "box"}
        claim = {"success": True, "summary": "shape=box"}
        for distance, status, nominal, passed in (
            (0.899, "inside", True, True), (0.90, "borderline", True, True),
            (0.99, "borderline", True, True), (1.0, "borderline", True, True),
            (1.02, "borderline", False, True), (1.10, "borderline", False, True),
            (1.1004, "outside", False, False),
        ):
            with self.subTest(distance=distance):
                result = score("approach", [red], [[0, distance, 0, 0, 1]], claim)
                self.assertEqual(result["geometry"]["target"], status)
                self.assertEqual(result["geometry_nominal"], nominal)
                self.assertEqual(result["geometry_accepted"], passed)
                self.assertEqual(result["success"], passed)

    def test_inspection_requires_target_and_support_in_the_same_frame(self):
        trace = [[0, 0, 0, 0, 1]]
        claim = {"success": True, "summary": "support=carton"}
        robot = {"pixels": 300, "distance_m": 1.25}
        hidden = {**robot, "pixels": 0}
        for targets, status, passed in (
            ([(robot, robot)], "borderline", True),
            ([(robot, hidden), (hidden, robot)], "no_evidence", False),
        ):
            with self.subTest(targets=targets):
                views = [{"time_s": i, "stored_robot": r, "robot_carton": c} for i, (r, c) in enumerate(targets)]
                result = score("inspection", [], trace, claim, views=views)
                self.assertEqual(result["geometry"]["photo"], status)
                self.assertFalse(result["geometry_nominal"])
                self.assertEqual(result["success"], passed)

    def test_patrol_accepts_nearby_stations_in_order(self):
        hidden = {"pixels": 0, "distance_m": 0}
        case = {"checkerboard_case": {"pixels": 300, "distance_m": 2.23}, "stored_robot": hidden}
        robot = {"checkerboard_case": hidden, "stored_robot": {"pixels": 300, "distance_m": 1.25}}
        trace = [[0, 0, 0, 0, 1], [4, 0.55, 0, 0, 1]]
        for frames, passed in (([case, robot], True), ([robot, case], False)):
            with self.subTest(ordered=passed):
                views = [dict(view, time_s=i) for i, view in enumerate(frames)]
                result = score("patrol", [], trace, {"success": True}, views=views)
                self.assertEqual(result["geometry"]["case"], "borderline")
                self.assertEqual(result["geometry"]["robot"], "borderline")
                if passed:
                    self.assertEqual(result["geometry"]["return"], "borderline")
                self.assertFalse(result["geometry_nominal"])
                self.assertEqual(result["success"], passed)

    def test_clearance_grades_physical_margins_and_copied_readings_separately(self):
        ranges = "nearest_m_per_30deg_start_forward_then_left"
        for forward, heading, decrease, band, nominal, passed in (
            (0.551, 7.99, 0.36, "inside", True, True),
            (0.55, 8, 0.35, "borderline", True, True),
            (0.50, 10, 0.30, "borderline", True, True),
            (0.45, 12, 0.25, "borderline", False, True),
            (0.449, 12.01, 0.24, "outside", False, False),
        ):
            with self.subTest(forward=forward, heading=heading, decrease=decrease):
                trace = [[1, 0, 0, 0, 1], [2, forward, 0, math.radians(heading), 1]]
                final = round(2 - decrease, 2)
                scans = [{"tool": "scan", "result": {"lidar_time_s": t, "ok": True, ranges: [value] * 12}}
                         for t, value in ((1, 2), (2, final))]
                claim = {"success": True, "summary": f"before=2.00 after={final:.2f} decrease={decrease:.2f}"}
                result = score("clearance", [], trace, claim, scans)
                self.assertEqual(result["geometry"], dict.fromkeys(("travel", "heading", "decrease"), band))
                self.assertEqual(result["geometry_nominal"], nominal)
                self.assertEqual(result["success"], passed)
                wrong = {**claim, "summary": claim["summary"].replace("before=2.00", "before=2.03")}
                self.assertFalse(score("clearance", [], trace, wrong, scans)["success"])

        missing = score("clearance", [], trace, claim, scans[:1])
        self.assertEqual(missing["geometry"], dict.fromkeys(("travel", "heading", "decrease"), "no_evidence"))
        self.assertFalse(missing["success"])

    def test_parallax_checks_both_thresholds_on_the_same_visible_pair(self):
        def view(time, radius, bearing):
            rad = math.radians(bearing)
            return {"time_s": time, "base_xy": [radius * math.cos(rad), radius * math.sin(rad)],
                    "checkerboard_case": {"pixels": 300, "distance_m": radius}}

        # Two poses at equal radius subtend the chosen angle and have the chosen chord length.
        trace = [[0, 0, 0, 0, 1]]
        for baseline, angle, status, nominal, passed in (
            (0.81, 23, "inside", True, True),
            (0.80, 22, "borderline", True, True),
            (0.75, 20, "borderline", True, True),
            (0.70, 18, "borderline", False, True),
            (0.699, 19, "outside", False, False),
            (0.72, 17.99, "outside", False, False),
        ):
            with self.subTest(baseline=baseline, angle=angle):
                radius = baseline / (2 * math.sin(math.radians(angle / 2)))
                frames = [view(1, radius, 0), view(2, radius, angle)]
                result = score("parallax", [], trace, {"success": True}, views=frames)
                self.assertEqual(result["geometry"]["photo_pair"], status)
                self.assertEqual(result["geometry_nominal"], nominal)
                self.assertEqual(result["success"], passed)

        # The wide angle and the long baseline occur in different pairs.
        frames = [view(1, 1, -12), view(2, 1, 12), view(3, 2, 0)]
        result = score("parallax", [], trace, {"success": True}, views=frames)
        self.assertEqual(result["geometry"]["photo_pair"], "outside")
        self.assertFalse(result["success"])
        duplicate = score("parallax", [], trace, {"success": True}, views=[frames[0], frames[0]])
        self.assertEqual(duplicate["geometry"]["photo_pair"], "no_evidence")
