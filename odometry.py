"""Relative planar Go2 odometry from loaded feet, joint encoders and the IMU."""

import math
from dataclasses import dataclass

import numpy as np

from locomotion import PERIOD

# Dimensions in metres from the Go2 leg and spherical foot geometry (FL, FR, RL, RR).
_HIP_X = np.array([0.1934, 0.1934, -0.1934, -0.1934])
_SIDE = np.array([1, -1, 1, -1])
_HIP_Y, _THIGH_OFFSET, _LINK_LENGTH = 0.0465, 0.0955, 0.213
_FOOT_OFFSET_X, _FOOT_RADIUS = -0.002, 0.022
_MIN_LOAD_N = 5.0
_MAX_SAMPLE_GAP_S = 1.5 * PERIOD


@dataclass(frozen=True)
class _Reading:
    time_s: float
    yaw: float
    position_xy: np.ndarray
    contact_spread_m: float
    unobserved_s: float

    def since(self, origin):
        # Report net displacement along the forward and left axes at the start of the interval.
        dx, dy = self.position_xy - origin.position_xy
        c, s = math.cos(origin.yaw), math.sin(origin.yaw)
        missing = self.unobserved_s - origin.unobserved_s
        return {
            "from_s": origin.time_s, "time_s": self.time_s,
            "forward_m": round(float(c * dx + s * dy), 3) if missing == 0 else None,
            "left_m": round(float(-s * dx + c * dy), 3) if missing == 0 else None,
            "contact_spread_m": round(self.contact_spread_m - origin.contact_spread_m, 3),
            "unobserved_s": round(missing, 3),
        }


class Odometry:
    """Accumulate observed steps in the horizontal frame defined by IMU yaw.

    The estimate assumes loaded feet roll without slipping on level ground.
    Contact spread sums the load-weighted disagreement between individual feet.
    It cannot detect common slip or IMU drift.
    """

    def __init__(self):
        self.position_xy = np.zeros(2)
        self.contact_spread_m = 0.0
        self.unobserved_s = 0.0
        self._previous = None

    def reading(self, yaw):
        return _Reading(self._previous[0], yaw, self.position_xy.copy(), self.contact_spread_m, self.unobserved_s)

    def update(self, packet, gravity, yaw):
        time_s = packet["time_s"]
        previous = self._previous
        if previous is not None and time_s <= previous[0]:
            if time_s < previous[0]:
                raise ValueError("Odometry requires increasing sensor timestamps.")
            return

        # Express the four foot centres in the body frame using the measured angles.
        abduction, thigh, knee = np.asarray(packet["joint_pos_rad"]).reshape(4, 3).T
        calf = thigh + knee
        x = -_LINK_LENGTH * (np.sin(thigh) + np.sin(calf)) + _FOOT_OFFSET_X * np.cos(calf)
        z = -_LINK_LENGTH * (np.cos(thigh) + np.cos(calf)) - _FOOT_OFFSET_X * np.sin(calf)
        lateral = _SIDE * _THIGH_OFFSET
        ca, sa = np.cos(abduction), np.sin(abduction)
        feet = np.column_stack((_HIP_X + x, _SIDE * _HIP_Y + ca * lateral - sa * z, sa * lateral + ca * z))

        # Project onto a level plane using estimated tilt and yaw at this sample.
        up = -np.asarray(gravity, dtype=float)
        left = np.array([0, up[2], -up[1]])
        left /= np.linalg.norm(left)
        forward = np.cross(left, up)
        c, s = math.cos(yaw), math.sin(yaw)
        axes = np.array([c * forward - s * left, s * forward + c * left])
        feet_xy = feet @ axes.T

        # A spherical sole rolls: its centre moves by omega x (radius * up) even without slip.
        hip_rate, thigh_rate, knee_rate = np.asarray(packet["joint_vel_rad_s"]).reshape(4, 3).T
        pitch_rate = thigh_rate + knee_rate
        omega = np.asarray(packet["gyro_rad_s"]) + np.column_stack((hip_rate, ca * pitch_rate, sa * pitch_rate))
        omega_xy = omega @ axes.T
        rolling_xy = _FOOT_RADIUS * np.column_stack((omega_xy[:, 1], -omega_xy[:, 0]))

        loads = np.array(packet["foot_force_n"])
        self._previous = time_s, feet_xy, rolling_xy, loads
        if previous is None:
            return
        last_time, last_feet, last_rolling, last_loads = previous
        dt = time_s - last_time
        support = np.minimum(last_loads, loads)
        planted = support >= _MIN_LOAD_N
        if dt > _MAX_SAMPLE_GAP_S or np.count_nonzero(planted) < 2:
            self.unobserved_s += dt
            return

        # Each continuously loaded foot provides an independent estimate of base motion.
        steps = (last_feet - feet_xy + 0.5 * dt * (last_rolling + rolling_xy))[planted]
        step = np.average(steps, axis=0, weights=support[planted])
        self.position_xy += step
        residuals = np.linalg.norm(steps - step, axis=1)
        self.contact_spread_m += float(np.average(residuals, weights=support[planted]))
