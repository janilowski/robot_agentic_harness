import base64
import json
import unittest
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from rig import AZIMUTH_STEP_DEG, ELEVATION_DEG, MAX_PACKET_BYTES, STEREO_HZ, Rig, configure_rig


class SensorTests(unittest.TestCase):
    def test_private_visibility_follows_the_cached_left_frame(self):
        spec = mj.MjSpec.from_file(str(Path(__file__).resolve().parents[1] / "scene.xml"))
        configure_rig(spec)
        # The nearer box completely hides the smaller one from the robot.
        for name, x, size in (("near", 1.0, 0.3), ("hidden", 2.0, 0.1)):
            body = spec.worldbody.add_body(name=name, pos=[x, 0, 0.4])
            body.add_geom(type=mj.mjtGeom.mjGEOM_BOX, size=[size] * 3)
        model = spec.compile()
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        rig = Rig(model, data, tracked_bodies=("near", "hidden"))
        self.addCleanup(rig.close)
        frame = rig.read("stereo")
        evidence = rig.frame_evidence
        self.assertGreater(evidence["near"]["pixels"], 0)
        self.assertEqual(evidence["hidden"], {"pixels": 0, "distance_m": 2.0})

        plain = Rig(model, data)
        self.addCleanup(plain.close)
        self.assertEqual(frame, plain.read("stereo"))
        self.assertEqual(plain.frame_evidence, {})

        # Turn away between exposures; the evidence must age with the RGB packet.
        data.qpos[3:7] = [0, 0, 0, 1]
        mj.mj_forward(model, data)
        self.assertIs(rig.read("stereo"), frame)
        self.assertIs(rig.frame_evidence, evidence)
        data.time += 1 / STEREO_HZ
        self.assertGreater(rig.read("stereo")["time_s"], frame["time_s"])
        self.assertEqual(rig.frame_evidence["near"]["pixels"], 0)

    def test_lidar_returns_the_desk_in_front_of_the_lab_wall(self):
        spec = mj.MjSpec.from_file(str(Path(__file__).resolve().parents[1] / "university.xml"))
        configure_rig(spec)
        model = spec.compile()
        data = mj.MjData(model)
        data.qpos[2] = 0.28
        mj.mj_forward(model, data)
        rig = Rig(model, data, seed=42)
        self.addCleanup(rig.close)

        # This beam meets the desktop's front edge at 2.24 m, with the wall at 3.02 m.
        scan = rig.read("lidar")
        ring = scan["elevation_deg"].index(7.5)
        self.assertAlmostEqual(scan["ranges_m"][ring][350 // AZIMUTH_STEP_DEG], 2.24, delta=0.07)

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
        self.assertEqual((stereo["width"], stereo["height"]), (512, 288))
        self.assertAlmostEqual(stereo["focal_px"], 205.65, places=2)
        self.assertLessEqual(len(json.dumps(stereo).encode()), MAX_PACKET_BYTES)
        for side in ("left_jpeg", "right_jpeg"):
            jpeg = np.frombuffer(base64.b64decode(stereo[side]), dtype=np.uint8)
            self.assertEqual(cv2.imdecode(jpeg, cv2.IMREAD_COLOR).shape, (288, 512, 3))
        self.assertNotEqual(stereo["left_jpeg"], stereo["right_jpeg"])
        self.assertGreater(stereo["depth_valid_fraction"], 0.1)
        # Camera is 25.5 cm ahead of the lidar on the body.
        self.assertAlmostEqual(stereo["depth_sectors_m"][1][1], 1.34, delta=0.18)
        mj.mj_step(model, data)
        self.assertIs(rig.read("stereo"), stereo)
        self.assertIs(rig.read("lidar"), laser)
        self.assertGreater(rig.read("proprio")["time_s"], imu["time_s"])

        # Check the near end of the depth range against the same physical wall.
        data.qpos[0] = 0.95
        data.time += 1 / STEREO_HZ
        mj.mj_forward(model, data)
        self.assertAlmostEqual(rig.read("stereo")["depth_sectors_m"][1][1], 0.38, delta=0.05)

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
