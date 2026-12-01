"""Go2 joint targets from onboard IMU and encoder observations at 50 Hz."""

import os
from pathlib import Path

os.environ["ORT_DISABLE_TELEMETRY"] = "1"

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
PERIOD = 0.02
LEGS = ("FL", "FR", "RL", "RR")
REST = np.array([-0.1, 0.9, -1.8, 0.1, 0.9, -1.8] * 2)
KP, KD = 20.0, 1.0
ACTION_SCALE = 0.5
MAX_TORQUE = 23.5
GRAVITY_M_S2 = 9.81
TILT_CORRECTION_PER_S = 0.8


class Locomotion:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self._policy = ort.InferenceSession(
            str(ROOT / "assets/policy/policy.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self._input = self._policy.get_inputs()[0].name
        self._previous = np.zeros(12, dtype=np.float32)
        self._time = None
        self.gravity = np.array([0.0, 0.0, -1.0])
        self.yaw = 0.0

    def _update_attitude(self, time_s, gyro, accel):
        dt = 0.0 if self._time is None else time_s - self._time
        self._time = time_s
        # Gyro integration carries tilt through impacts and brief free fall.
        self.gravity += np.cross(self.gravity, gyro) * dt
        magnitude = np.linalg.norm(accel)
        if abs(magnitude - GRAVITY_M_S2) < 0.2 * GRAVITY_M_S2:
            # At rest, specific force points up. Slowly correct accumulated tilt.
            self.gravity -= (self.gravity + accel / magnitude) * TILT_CORRECTION_PER_S * dt
        self.gravity /= np.linalg.norm(self.gravity)

        if not np.isfinite(self.gravity).all() or self.gravity[2] > -0.5:
            raise RuntimeError("IMU indicates excessive tilt or invalid measurements.")
        # Relative heading integrates gyro yaw rate corrected for roll and pitch.
        yz = self.gravity[1:]
        self.yaw -= float(yz @ gyro[1:] / (yz @ yz)) * dt

    def targets(self, packet, command):
        """Return twelve joint angles for a body-frame (vx, vy, yaw rate) command."""
        gyro = np.asarray(packet["gyro_rad_s"])
        self._update_attitude(packet["time_s"], gyro, np.asarray(packet["accel_m_s2"]))
        observation = np.concatenate((
            gyro, self.gravity, command, np.asarray(packet["joint_pos_rad"]) - REST,
            packet["joint_vel_rad_s"], self._previous,
        )).astype(np.float32)
        if not np.isfinite(observation).all():
            raise ValueError("Invalid locomotion observation.")

        self._previous = self._policy.run(None, {self._input: observation[None]})[0][0]
        return (REST + ACTION_SCALE * self._previous).tolist()
