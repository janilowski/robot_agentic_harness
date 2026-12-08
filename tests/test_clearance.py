import math
import unittest

from evaluation import score
from skills import Skills
from world import World


class ClearanceTests(unittest.TestCase):
    def test_reference_walk_measures_front_clearance(self):
        room = World(1, scene="university", trial="clearance")
        self.addCleanup(room.close)
        poses = {}

        def exchange(channel, argument):
            packet = room.exchange(channel, argument)
            if channel in ("proprio", "step"):
                poses[packet["time_s"]] = room.data.qpos[:7].copy()
            return packet

        robot = Skills(exchange)
        start = robot.scan()
        walk = robot.walk(speed_m_s=0.5, seconds=2)
        end = robot.scan()

        measured = walk["odometry_this_walk"]
        self.assertEqual(measured["from_s"], start["gyro_angle_time_s"])
        self.assertEqual(measured["time_s"], end["gyro_angle_time_s"])
        self.assertEqual(measured["unobserved_s"], 0)
        self.assertEqual(measured, end["odometry_since_start"])

        # Compare with the private base pose at both encoder sample times.
        first, last = poses[measured["from_s"]], poses[measured["time_s"]]
        w, x, y, z = first[3:]
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        dx, dy = last[:2] - first[:2]
        forward = math.cos(yaw) * dx + math.sin(yaw) * dy
        left = -math.sin(yaw) * dx + math.cos(yaw) * dy
        self.assertLess(math.dist((measured["forward_m"], measured["left_m"]), (forward, left)), 0.03)

        before, after = (scan["nearest_m_per_30deg_start_forward_then_left"][0] for scan in (start, end))
        robot.complete_mission(True, f"Front LiDAR, metres. before={before:.2f} after={after:.2f} "
                                     f"decrease={before - after:.2f}")
        actions = [{"tool": "scan", "result": start}, {"tool": "walk", "result": walk}, {"tool": "scan", "result": end}]
        result = score("clearance", [], room.trace, robot.claim, actions)
        self.assertTrue(result["success"], result)
