"""Robot actions over the sensor and position-servo interface."""

import base64
import math

import numpy as np

from locomotion import Locomotion, PERIOD
from odometry import Odometry

STOP_SECONDS = 0.6
CLEARANCE_M = 0.65


class Skills:
    def __init__(self, exchange):
        self._exchange = exchange
        self._policy = Locomotion()
        self._odometry = Odometry()
        self._packet = exchange("proprio", None)
        self.claim = None
        # The controller settles using its own instruments before accepting a mission.
        for _ in range(round(1 / PERIOD)):
            self._tick(0, 0)
        self._initial_yaw = self._policy.yaw
        self._origin = self._odometry.reading(self._initial_yaw)

    def _tick(self, forward, turn):
        target = self._policy.targets(self._packet, (forward, 0, turn))
        self._gyro_time_s = self._packet["time_s"]
        self._odometry.update(self._packet, self._policy.gravity, self._policy.yaw)
        self._packet = self._exchange("step", target)

    def _state(self):
        p = self._packet
        return {
            "time_s": p["time_s"],
            "gyro_angle_time_s": self._gyro_time_s,
            "odometry_since_start": self._odometry.reading(self._policy.yaw).since(self._origin),
            "gyro_heading_change_deg": round(math.degrees(self._policy.yaw - self._initial_yaw), 1),
            "gyro_rad_s": [round(x, 2) for x in p["gyro_rad_s"]],
            "accel_m_s2": [round(x, 2) for x in p["accel_m_s2"]],
            "foot_force_n_FL_FR_RL_RR": [round(x, 1) for x in p["foot_force_n"]],
        }

    def observe(self):
        frame = self._exchange("stereo", None)
        return {
            "ok": True, **self._state(), "camera_time_s": frame["time_s"],
            "image_jpeg": base64.b64decode(frame["left_jpeg"], validate=True),
            "image_width": frame["width"], "image_height": frame["height"],
            "focal_px": frame["focal_px"], "baseline_m": frame["baseline_m"],
            "stereo_depth_m_top_to_bottom_left_to_right": frame["depth_sectors_m"],
            "valid_depth_fraction": frame["depth_valid_fraction"],
            "uncertainty": "Median optical-axis depths over image thirds; null means insufficient stereo matches.",
        }

    def scan(self):
        scan = self._exchange("lidar", None)
        angles = np.asarray(scan["elevation_deg"])
        ranges = np.asarray(scan["ranges_m"], dtype=float)
        # Horizontal and near-horizontal beams see obstacles at different heights.
        bands = ranges[np.abs(angles) <= 8]
        az = np.arange(ranges.shape[1]) * scan["azimuth_step_deg"]
        sectors = []
        for center in range(0, 360, 30):
            sector = bands[:, np.abs((az - center + 180) % 360 - 180) < 15.01]
            hits = sector[np.isfinite(sector)]
            sectors.append(round(float(hits.min()), 2) if hits.size else None)
        return {
            "ok": True, **self._state(), "lidar_time_s": scan["time_s"],
            "nearest_m_per_30deg_start_forward_then_left": sectors,
            "return_fraction": round(float(np.isfinite(bands).mean()), 2),
            "uncertainty": "Nearest beam return per sector. Narrow or low obstacles can fall between beams.",
        }

    def walk(self, speed_m_s, seconds):
        if not 0.1 <= speed_m_s <= 0.65 or not 0.2 <= seconds <= 4:
            raise ValueError("Walk request outside speed or duration limits.")
        start = self._packet["time_s"]
        origin = self._odometry.reading(self._policy.yaw)
        reason = None
        for tick in range(round(seconds / PERIOD)):
            if tick % 5 == 0:  # Refresh the guard at the 10 Hz lidar rate.
                scan = self._exchange("lidar", None)
                ranges = np.asarray(scan["ranges_m"], dtype=float)
                front = ranges[np.asarray(scan["elevation_deg"]) <= 1][:, [0, 1, 2, -2, -1]]
                hits = front[np.isfinite(front)]
                if hits.size < 3 or hits.min() < CLEARANCE_M:
                    reason = "Forward clearance is low or unknown. Stopped."
                    break
            self._tick(speed_m_s, 0)
        moving = self._packet["time_s"] - start
        result = self.stop()
        result.update(ok=reason is None, drive_time_s=round(moving, 2),
                      odometry_this_walk=self._odometry.reading(self._policy.yaw).since(origin),
                      uncertainty="Foot disagreement excludes common slip and gyro drift.")
        if reason:
            result["error"] = reason
        return result

    def turn(self, degrees):
        if not 0 < abs(degrees) <= 120:
            raise ValueError("Turn request outside angle limits.")
        start = self._policy.yaw
        goal = start + math.radians(degrees)
        for _ in range(round(8 / PERIOD)):
            error = goal - self._policy.yaw
            if abs(error) <= math.radians(2):
                break
            rate = math.copysign(min(1, max(0.35, 2 * abs(error))), error)
            self._tick(0, rate)
        result = self.stop()
        measured = math.degrees(self._policy.yaw - start)
        result.update(ok=abs(measured - degrees) < 8, estimated_turn_deg=round(measured, 1),
                      uncertainty="Relative gyro integration; heading can drift.")
        if not result["ok"]:
            result["error"] = "Turn ended outside tolerance."
        return result

    def stop(self):
        for _ in range(round(STOP_SECONDS / PERIOD)):
            self._tick(0, 0)
        return {"ok": True, **self._state(), "status": "Zero velocity commanded."}

    def complete_mission(self, success, summary):
        result = self.stop()
        self.claim = {"success": success, "summary": summary}
        return result
