import math
import unittest

from evaluation import score
from skills import Skills
from world import World


class ParallaxTests(unittest.TestCase):
    def test_only_a_visible_pair_from_different_sides_counts(self):
        trace = [[0, 0, 0, 0, 1]]
        claim = {"success": True}
        # The case is at (0, 0). The first station is two metres west of it.
        first = {"time_s": 1, "base_xy": [-2, 0],
                 "checkerboard_case": {"pixels": 300, "distance_m": 2}}
        side = {"time_s": 2, "base_xy": [-2, 1],
                "checkerboard_case": {"pixels": 300, "distance_m": math.sqrt(5)}}
        straight = {"time_s": 2, "base_xy": [-1, 0],
                    "checkerboard_case": {"pixels": 300, "distance_m": 1}}
        hidden = {**side, "checkerboard_case": {"pixels": 0, "distance_m": math.sqrt(5)}}
        close_a = {**first, "base_xy": [-0.5, 0], "checkerboard_case": {"pixels": 300, "distance_m": 0.5}}
        close_b = {**close_a, "time_s": 2, "base_xy": [0, -0.45], "checkerboard_case": {"pixels": 300, "distance_m": 0.45}}
        for reason, views, passed in (
            ("lateral travel", [first, side], True),
            ("same position after a turn", [first, {**first, "time_s": 2}], False),
            ("cached exposure", [first, first], False),
            ("straight toward case", [first, straight], False),
            ("large angle over a short baseline", [close_a, close_b], False),
            ("case occluded", [first, hidden], False),
            ("image budget exhausted", [first] * 8 + [side], False),
        ):
            with self.subTest(reason=reason):
                result = score("parallax", [], trace, claim, views=views)
                self.assertEqual(result["success"], passed)

    def test_reference_route_photographs_the_case_from_two_stations(self):
        world = World(1, scene="university", trial="parallax")
        self.addCleanup(world.close)
        robot = Skills(world.exchange)
        robot.observe()
        robot.turn(65)
        self.assertTrue(robot.walk(speed_m_s=0.55, seconds=2.8)["ok"])
        robot.turn(-110)
        robot.observe()
        robot.complete_mission(True, "Took two views of the checkerboard case.")
        result = score("parallax", [], world.trace, robot.claim, views=world.camera_views)
        self.assertTrue(result["success"], result)
