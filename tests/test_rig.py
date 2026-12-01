import base64
import unittest
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from rig import AZIMUTH_STEP_DEG, ELEVATION_DEG, HEIGHT, MAX_PACKET_BYTES, WIDTH, Rig, configure_rig


class SensorTests(unittest.TestCase):
    def test_onboard_measurements_against_calibration_wall(self):
        spec = mj.MjSpec.from_file(str(Path(__file__).resolve().parents[1] / "scene.xml"))
        configure_rig(spec)
        # A textured calibration wall gives an independent depth reference.
        rng = np.random.default_rng(42)
        for y in np.arange(-1.6, 1.7, 0.1):
            for z in np.arange(0.05, 1.3, 0.1):
                intensity = rng.uniform(0.15, 1)
                spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_BOX,
                                        pos=[1.6, y, z], size=[0.02, 0.05, 0.05],
                                        rgba=[intensity, intensity, intensity, 1])
        model = spec.compile()
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        rig = Rig(model, data, seed=42)
        self.addCleanup(rig.close)
        imu = rig.read("proprio")
        self.assertEqual(len(imu["joint_pos_rad"]), 12)
        self.assertEqual(len(imu["foot_force_n"]), 4)
        self.assertEqual(len(imu["accel_m_s2"]), 3)
        self.assertEqual(imu, rig.read("proprio"))

        laser = rig.read("lidar")
        self.assertEqual(len(laser["ranges_m"]), len(ELEVATION_DEG))
        horizontal = laser["ranges_m"][len(ELEVATION_DEG) // 2]
        self.assertEqual(len(horizontal), 360 // AZIMUTH_STEP_DEG)
        self.assertAlmostEqual(horizontal[0], 1.58, delta=0.07)

        stereo = rig.read("stereo")
        for side in ("left_jpeg", "right_jpeg"):
            jpeg = np.frombuffer(base64.b64decode(stereo[side]), dtype=np.uint8)
            self.assertEqual(cv2.imdecode(jpeg, cv2.IMREAD_COLOR).shape, (HEIGHT, WIDTH, 3))
        self.assertNotEqual(stereo["left_jpeg"], stereo["right_jpeg"])
        self.assertGreater(stereo["depth_valid_fraction"], 0.1)
        # Camera is 25.5 cm ahead of the lidar on the body.
        self.assertAlmostEqual(stereo["depth_sectors_m"][1][1], 1.34, delta=0.18)
        mj.mj_step(model, data)
        self.assertIs(rig.read("stereo"), stereo)
        self.assertIs(rig.read("lidar"), laser)
        self.assertGreater(rig.read("proprio")["time_s"], imu["time_s"])

        # Providers are installed inside the plant. A channel can only be read.
        rig.register_sensor("calibration", 5, lambda: {"volts": 2.5})
        self.assertEqual(rig.read("calibration")["volts"], 2.5)
        with self.assertRaises(ValueError):
            rig.register_sensor("step", 5, dict)
        with self.assertRaises(ValueError):
            rig.read("_data")
        rig.register_sensor("oversize", 5, lambda: {"bytes": "x" * MAX_PACKET_BYTES})
        with self.assertRaises(ValueError):
            rig.read("oversize")

    def test_occluded_object_and_spectator_do_not_change_sensor_packets(self):
        packets = []
        for variant in (0, 1):
            spec = mj.MjSpec.from_file(str(Path(__file__).resolve().parents[1] / "scene.xml"))
            # Change information a world observer could see behind an opaque wall.
            spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_BOX,
                                    pos=[1.0, 0, 0.8], size=[0.05, 2, 1])
            spec.worldbody.add_geom(name=f"private_label_{variant}", type=mj.mjtGeom.mjGEOM_SPHERE,
                                    pos=[1.5 + variant, 0.1 * variant, 0.4], size=[0.1, 0, 0],
                                    rgba=[variant, 0, 1 - variant, 1])
            spec.worldbody.add_camera(name="spectator", pos=[3, variant, 2 + variant])
            configure_rig(spec)
            model = spec.compile()
            data = mj.MjData(model)
            mj.mj_forward(model, data)
            rig = Rig(model, data, seed=21)
            try:
                packets.append((rig.read("proprio"), rig.read("lidar"), rig.read("stereo")))
            finally:
                rig.close()
            del model, data, rig

        self.assertEqual(packets[0], packets[1])
        proprio, lidar, stereo = packets[0]
        self.assertEqual(set(proprio), {"time_s", "accel_m_s2", "gyro_rad_s",
                                        "joint_pos_rad", "joint_vel_rad_s", "foot_force_n"})
        self.assertEqual(set(lidar), {"time_s", "elevation_deg", "azimuth_step_deg", "min_m", "max_m", "ranges_m"})
        self.assertEqual(set(stereo), {"time_s", "left_jpeg", "right_jpeg", "width", "height",
                                      "focal_px", "baseline_m", "depth_sectors_m", "depth_valid_fraction"})
