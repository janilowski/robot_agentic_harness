import math
import unittest

import numpy as np

from odometry import Odometry


class OdometryTests(unittest.TestCase):
    def setUp(self):
        self.odometry = Odometry()
        self.packet = {"time_s": 0.0, "joint_pos_rad": [0.0] * 12,
                       "joint_vel_rad_s": [0.0] * 12, "gyro_rad_s": [0.0] * 3,
                       "foot_force_n": [40.0, 0.0, 0.0, 40.0]}

    def test_loaded_feet_and_round_soles_measure_translation_in_the_heading_frame(self):
        self.packet["joint_vel_rad_s"][1::3] = [1.0, 0.0, 0.0, 1.0]
        self.odometry.update(self.packet, [0, 0, -1], math.pi / 2)
        self.packet["time_s"] = 0.02
        self.packet["joint_pos_rad"][1::3] = [0.02, -0.8, 0.7, 0.02]
        self.odometry.update(self.packet, [0, 0, -1], math.pi / 2)
        # Two supporting thighs pitch forward. The unloaded legs may swing freely.
        expected = 0.426 * math.sin(0.02) + 0.002 * (math.cos(0.02) - 1) + 0.022 * 0.02
        np.testing.assert_allclose(self.odometry.position_xy, [0, expected], atol=1e-12)
        self.assertAlmostEqual(self.odometry.contact_spread_m, 0)
        self.assertEqual(self.odometry.unobserved_s, 0)

    def test_contact_loss_and_a_sampling_gap_leave_an_observable_later_interval(self):
        self.odometry.update(self.packet, [0, 0, -1], 0)
        origin = self.odometry.reading(0)
        self.packet.update(time_s=0.02, foot_force_n=[0, 30, 10, 0])
        self.odometry.update(self.packet, [0, 0, -1], 0)
        self.assertAlmostEqual(self.odometry.unobserved_s, 0.02)
        self.packet["time_s"] = 0.12
        self.odometry.update(self.packet, [0, 0, -1], 0)
        self.assertAlmostEqual(self.odometry.unobserved_s, 0.12)
        np.testing.assert_array_equal(self.odometry.position_xy, [0, 0])
        supported_start = self.odometry.reading(0)
        self.packet["time_s"] = 0.14
        self.packet["joint_pos_rad"][1::3] = [0, 0.02, 0.01, 0]
        self.odometry.update(self.packet, [0, 0, -1], 0)
        self.assertAlmostEqual(self.odometry.unobserved_s, 0.12)
        # Disagreeing contacts contribute in proportion to the load they carried.
        pitch = np.array([0.02, 0.01])
        step = 0.426 * np.sin(pitch) + 0.002 * (np.cos(pitch) - 1)
        self.assertAlmostEqual(self.odometry.position_xy[0], 0.75 * step[0] + 0.25 * step[1])
        self.assertGreater(self.odometry.contact_spread_m, 0)
        end = self.odometry.reading(0)
        self.assertIsNone(end.since(origin)["forward_m"])
        self.assertIsNone(end.since(origin)["left_m"])
        self.assertEqual(end.since(origin)["unobserved_s"], 0.12)
        self.assertGreater(end.since(supported_start)["forward_m"], 0)
        # A cached packet carries no additional motion or uncertainty.
        position = self.odometry.position_xy.copy()
        spread = self.odometry.contact_spread_m
        self.odometry.update(self.packet, [0, 0, -1], 0)
        np.testing.assert_array_equal(self.odometry.position_xy, position)
        self.assertEqual(self.odometry.contact_spread_m, spread)
