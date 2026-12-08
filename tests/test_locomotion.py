import math
import unittest

import numpy as np

from locomotion import GRAVITY_M_S2, PERIOD, REST, Locomotion
from skills import Skills


class LocomotionTests(unittest.TestCase):
    def setUp(self):
        self.controller = Locomotion()
        self.packet = {
            "time_s": 0.0, "gyro_rad_s": [0.0] * 3, "accel_m_s2": [0.0, 0.0, GRAVITY_M_S2],
            "joint_pos_rad": REST.tolist(), "joint_vel_rad_s": [0.0] * 12,
            "foot_force_n": [38.0] * 4,
        }

    def test_pretrained_policy_responds_using_only_sensor_packets(self):
        first = self.controller.targets(self.packet, (0.5, 0, 0))
        self.packet["time_s"] = PERIOD
        second = self.controller.targets(self.packet, (0.5, 0, 0))
        self.assertEqual(len(first), 12)
        self.assertTrue(np.isfinite(first).all())
        self.assertFalse(np.allclose(first, second))
        np.testing.assert_array_equal(self.controller.gravity, [0, 0, -1])

    def test_gyro_tracks_turn_during_acceleration(self):
        self.packet.update(gyro_rad_s=[0.0, 0.0, 0.75], accel_m_s2=[20.0, 0.0, 0.0])
        for tick in range(51):
            self.packet["time_s"] = PERIOD * tick
            self.controller.targets(self.packet, (0, 0, 0))
        self.assertAlmostEqual(self.controller.yaw, 0.75)
        np.testing.assert_array_equal(self.controller.gravity, [0, 0, -1])

    def test_reported_angle_uses_its_imu_sample_time(self):
        # A known yaw rate starts after the one-second settling period.
        def exchange(channel, argument):
            if channel == "step":
                t = round(self.packet["time_s"] + PERIOD, 4)
                self.packet = {**self.packet, "time_s": t, "gyro_rad_s": [0, 0, float(t > 1)]}
            return self.packet

        result = Skills(exchange).stop()
        angle = math.radians(result["gyro_heading_change_deg"])
        self.assertAlmostEqual(angle, result["gyro_angle_time_s"] - 1, delta=0.001)

    def test_stationary_accelerometer_corrects_tilt(self):
        gravity = np.array([0.3, 0.0, -np.sqrt(1 - 0.3**2)])
        self.packet["accel_m_s2"] = (-GRAVITY_M_S2 * gravity).tolist()
        for tick in range(251):
            self.packet["time_s"] = PERIOD * tick
            self.controller.targets(self.packet, (0, 0, 0))
        np.testing.assert_allclose(self.controller.gravity, gravity, atol=0.01)
