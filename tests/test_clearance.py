import unittest

from evaluation import score
from skills import Skills
from world import World


class ClearanceTests(unittest.TestCase):
    def test_reference_walk_measures_front_clearance(self):
        room = World(1, scene="university", trial="clearance")
        self.addCleanup(room.close)
        robot = Skills(room.exchange)
        start = robot.scan()
        walk = robot.walk(speed_m_s=0.5, seconds=2)
        end = robot.scan()

        before, after = (scan["nearest_m_per_30deg_start_forward_then_left"][0] for scan in (start, end))
        robot.complete_mission(True, f"Front LiDAR, metres. before={before:.2f} after={after:.2f} "
                                     f"decrease={before - after:.2f}")
        actions = [{"tool": "scan", "result": start}, {"tool": "walk", "result": walk}, {"tool": "scan", "result": end}]
        result = score("clearance", [], room.trace, robot.claim, actions)
        self.assertTrue(result["success"], result)
