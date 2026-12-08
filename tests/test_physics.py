"""Privileged gait measurements. The policy receives only the noisy sensor packets."""

import math
import unittest

import cv2
import mujoco as mj
import numpy as np

from evaluation import score
from locomotion import LEGS, PERIOD, Locomotion
from skills import Skills
from world import World


class PhysicsTests(unittest.TestCase):
    def test_reference_patrol_inspects_both_stations_and_returns(self):
        world = World(1, scene="university", trial="patrol")
        self.addCleanup(world.close)
        robot = Skills(world.exchange)

        # Approach the upright checkerboard, then cross the aisle to the stored robot.
        robot.turn(-23)
        robot.walk(speed_m_s=0.55, seconds=1.7)
        robot.observe()
        robot.turn(-120)
        robot.turn(-60)
        robot.walk(speed_m_s=0.55, seconds=3.35)
        robot.observe()

        robot.turn(-120)
        robot.turn(-55)
        robot.walk(speed_m_s=0.55, seconds=1.4)
        robot.complete_mission(True, "Inspected both stations and returned.")
        result = score("patrol", world.objects, world.trace, robot.claim, views=world.camera_views)
        self.assertTrue(result["success"], result)

    def test_recall_target_is_visible_in_first_camera_frame(self):
        world = World(3, trial="recall")
        self.addCleanup(world.close)
        frame = Skills(world.exchange).observe()
        image = cv2.imdecode(np.frombuffer(frame["image_jpeg"], np.uint8), cv2.IMREAD_COLOR)
        blue, green, red = image[image.shape[0] // 2, image.shape[1] // 2].tolist()
        # Seed 3 has a blue target. The floor also has a slight blue tint.
        self.assertGreater(blue, 2 * max(green, red))

    def test_university_visitor_chair_moves_independently(self):
        world = World(42, "university")
        self.addCleanup(world.close)
        floor = world.data.geom("lab_floor").xpos.copy()
        chair = world.model.body("laptop_visitor_chair").id
        start = world.data.body(chair).xpos.copy()

        # A horizontal push should slide the chair while its feet stay on the floor.
        world.data.xfrc_applied[chair, 0] = 70
        mj.mj_step(world.model, world.data, nstep=150)
        displacement = world.data.body(chair).xpos - start
        self.assertGreater(displacement[0], 0.1)
        self.assertLess(abs(displacement[2]), 0.05)
        np.testing.assert_array_equal(world.data.geom("lab_floor").xpos, floor)

    def test_university_spawn_has_room_to_walk(self):
        world = World(42, "university")
        self.addCleanup(world.close)
        policy = Locomotion()

        # Settle the robot before measuring its forward travel from the spawn point.
        for velocity in (0.0, 0.5):
            start = world.data.qpos[:2].copy()
            heading = world.data.body("base").xmat.reshape(3, 3)[:2, 0].copy()
            for _ in range(round(1 / PERIOD)):
                angles = policy.targets(world.exchange("proprio", None), (velocity, 0, 0))
                world.exchange("step", angles)
                self.assertGreater(world.data.body("base").xmat[8], 0.7)

        self.assertGreater((world.data.qpos[:2] - start) @ heading, 0.20)
        scan = world.exchange("lidar", None)["ranges_m"]
        horizontal = scan[len(scan) // 2]
        self.assertGreater(sum(distance is not None for distance in horizontal), len(horizontal) // 2)

    def test_sensor_driven_walk_turn_and_stop(self):
        world = World(31)
        self.addCleanup(world.close)
        policy = Locomotion()
        feet = [world.model.geom(leg).id for leg in LEGS]
        floor = world.model.geom("ground").id

        def drive(command, seconds):
            contacts, headings = [], []
            for _ in range(round(seconds / PERIOD)):
                sensors = world.exchange("proprio", None)
                angles = policy.targets(sensors, command)
                world.exchange("step", angles)

                rotation = world.data.body("base").xmat.reshape(3, 3)
                headings.append(math.atan2(rotation[1, 0], rotation[0, 0]))
                pairs = world.data.contact.geom
                contacts.append(np.isin(feet, pairs[np.any(pairs == floor, axis=1)]))
                self.assertGreater(rotation[2, 2], 0.7)
            return np.unwrap(headings), np.array(contacts)

        drive((0, 0, 0), 1)
        origin = world.data.qpos[:2].copy()
        forward = world.data.body("base").xmat.reshape(3, 3)[:2, 0].copy()
        _, contacts = drive((0.5, 0, 0), 2)
        displacement = world.data.qpos[:2] - origin
        self.assertGreater(displacement @ forward, 0.45)
        switches = np.count_nonzero(np.diff(contacts, axis=0), axis=0)
        self.assertTrue(np.all(switches >= 4), switches)

        for sign in (1, -1):
            start = policy.yaw
            headings, _ = drive((0, 0, sign * 0.7), 3)
            rotation = headings[-1] - headings[0]
            self.assertGreater(sign * rotation, 0.5)
            self.assertAlmostEqual(rotation, policy.yaw - start, delta=0.25)

        drive((0, 0, 0), 1)
        self.assertGreater(world.data.qpos[2], 0.25)
        self.assertLess(np.linalg.norm(world.data.qvel[:2]), 0.05)
