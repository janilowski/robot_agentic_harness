"""Simulated transducers. Only the physics process may import this module."""

import base64
import json

import cv2
import mujoco as mj
import numpy as np

LEGS = ("FL", "FR", "RL", "RR")
WIDTH, HEIGHT = 512, 288
JPEG_QUALITY = 88
DEPTH_WIDTH, DEPTH_HEIGHT = 256, 144
BASELINE_M, VERTICAL_FOV = 0.12, 70.0
FOCAL_PX = HEIGHT / (2 * np.tan(np.deg2rad(VERTICAL_FOV / 2)))
DEPTH_FOCAL_PX = FOCAL_PX * DEPTH_HEIGHT / HEIGHT
STEREO_HZ, LIDAR_HZ = 5, 10
STEREO_RANGE_M = (0.30, 6.0)
LIDAR_RANGE_M = (0.35, 12.0)
_LIDAR_GEOM_GROUPS = np.array([1, 1, 1, 0, 1, 1], np.uint8)
ELEVATION_DEG = np.linspace(-22.5, 22.5, 7)
AZIMUTH_STEP_DEG = 5
MAX_SENSOR_STREAMS = 8
MAX_PACKET_BYTES = 128 * 1024


def configure_rig(spec):
    """Attach rectified cameras, an OS1-style lidar origin and physical transducers."""
    body = spec.body("base")
    pitch = np.deg2rad(7)
    for name, y in (("zed_left", BASELINE_M / 2), ("zed_right", -BASELINE_M / 2)):
        body.add_camera(name=name, pos=[0.255, y, 0.105], fovy=VERTICAL_FOV,
                        xyaxes=[0, -1, 0, np.sin(pitch), 0, np.cos(pitch)])
    body.add_site(name="lidar_origin", pos=[0, 0, 0.18], size=[0.002, 0, 0], group=5)
    obj, sensor = mj.mjtObj, mj.mjtSensor
    spec.add_sensor(name="gyro", type=sensor.mjSENS_GYRO, objtype=obj.mjOBJ_SITE, objname="imu")
    spec.add_sensor(name="accel", type=sensor.mjSENS_ACCELEROMETER, objtype=obj.mjOBJ_SITE, objname="imu")
    for leg in LEGS:
        foot = leg + "_pad"
        spec.body(leg + "_calf").add_site(name=foot, pos=[-0.002, 0, -0.213],
                                          size=[0.027, 0, 0], group=5)
        spec.add_sensor(name=leg + "_load", type=sensor.mjSENS_TOUCH, objtype=obj.mjOBJ_SITE, objname=foot)
        for part in ("hip", "thigh", "calf"):
            joint = f"{leg}_{part}_joint"
            spec.add_sensor(name=joint + "_q", type=sensor.mjSENS_JOINTPOS, objtype=obj.mjOBJ_JOINT, objname=joint)
            spec.add_sensor(name=joint + "_dq", type=sensor.mjSENS_JOINTVEL, objtype=obj.mjOBJ_JOINT, objname=joint)


class Rig:
    def __init__(self, model, data, seed=0, *, tracked_bodies=()):
        self._model, self._data = model, data
        # Separate generators keep camera queries independent of motor feedback.
        self._enc_rng, self._imu_rng, self._lidar_rng, self._rgb_rng = (
            np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)
        )
        self._gyro_bias = self._imu_rng.normal(0, 0.003, 3)
        self._accel_bias = self._imu_rng.normal(0, 0.025, 3)
        names = [f"{leg}_{part}_joint" for leg in LEGS for part in ("hip", "thigh", "calf")]
        self._q_adr = [model.sensor(n + "_q").adr[0] for n in names]
        self._dq_adr = [model.sensor(n + "_dq").adr[0] for n in names]
        self._force_adr = [model.sensor(leg + "_load").adr[0] for leg in LEGS]
        self._lidar_site = model.site("lidar_origin").id
        az, el = np.meshgrid(np.deg2rad(np.arange(0, 360, AZIMUTH_STEP_DEG)), np.deg2rad(ELEVATION_DEG))
        self._rays = np.column_stack(((np.cos(el)*np.cos(az)).ravel(), (np.cos(el)*np.sin(az)).ravel(), np.sin(el).ravel()))
        self._renderer = None
        self._tracked_bodies = {name: model.body(name).id for name in tracked_bodies}
        self.frame_evidence = {}
        self._options = mj.MjvOption()
        self._options.sitegroup[:] = 0  # Diagnostic markers are invisible to the ZED.
        self._matcher = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=48, blockSize=5, P1=8*25, P2=32*25,
            uniquenessRatio=12, speckleWindowSize=35, speckleRange=2,
        )
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
        self._encoder_tick = self._imu_tick = -1
        self._providers = {}
        self._latest = {}
        self.register_sensor("stereo", STEREO_HZ, self._capture_stereo)
        self.register_sensor("lidar", LIDAR_HZ, self._capture_lidar)

    def register_sensor(self, name, hz, capture):
        """Install a trusted provider returning one bounded JSON observation per acquisition."""
        if (not name.isidentifier() or name.startswith("_") or name in self._providers
                or name in {"step", "finish", "proprio"}):
            raise ValueError("Invalid or reserved sensor name.")
        if len(self._providers) >= MAX_SENSOR_STREAMS or not 0 < hz <= 50 or not callable(capture):
            raise ValueError("Sensor exceeds stream limits or has no capture function.")
        self._providers[name] = (hz, capture)

    def read(self, channel):
        if channel == "proprio":
            return self.proprio()
        if not isinstance(channel, str) or channel not in self._providers:
            raise ValueError("Unknown instrument channel.")
        hz, capture = self._providers[channel]
        tick = int(self._data.time * hz + 1e-7)
        cached = self._latest.get(channel)
        if cached is None or cached[0] != tick:
            packet = {**capture(), "time_s": round(self._data.time, 4)}
            if len(json.dumps(packet, allow_nan=False).encode()) > MAX_PACKET_BYTES:
                raise ValueError("Sensor packet exceeds byte limit.")
            self._latest[channel] = tick, packet
        return self._latest[channel][1]

    def encoders(self):
        tick = round(self._data.time / self._model.opt.timestep)
        if tick != self._encoder_tick:
            s = self._data.sensordata
            self._q = s[self._q_adr] + self._enc_rng.normal(0, 0.0004, 12)
            self._dq = s[self._dq_adr] + self._enc_rng.normal(0, 0.014, 12)
            self._encoder_tick = tick
        return self._q, self._dq

    def proprio(self):
        tick = round(self._data.time / self._model.opt.timestep)
        if tick != self._imu_tick:
            q, dq = self.encoders()
            accel = self._data.sensor("accel").data + self._accel_bias + self._imu_rng.normal(0, 0.07, 3)
            gyro = self._data.sensor("gyro").data + self._gyro_bias + self._imu_rng.normal(0, 0.006, 3)
            forces = self._data.sensordata[self._force_adr] + self._imu_rng.normal(0, 0.35, 4)
            self._proprio = {
                "time_s": round(self._data.time, 4),
                "accel_m_s2": np.clip(accel, -157, 157).tolist(),
                "gyro_rad_s": np.clip(gyro, -35, 35).tolist(),
                "joint_pos_rad": q.tolist(), "joint_vel_rad_s": dq.tolist(),
                "foot_force_n": np.clip(forces, 0, 300).tolist(),
            }
            self._imu_tick = tick
        return self._proprio

    def _capture_lidar(self):
        site = self._data.site(self._lidar_site)
        beams = self._rays @ site.xmat.reshape(3, 3).T
        origin = site.xpos
        # MuJoCo 3.8's batched rays can skip the nearest surface of a compound body.
        ranges = np.fromiter(
            (mj.mj_ray(self._model, self._data, origin, ray, _LIDAR_GEOM_GROUPS, 1, -1, None) for ray in beams),
            dtype=float, count=len(beams),
        )
        ranges += self._lidar_rng.normal(0, 0.015, len(beams))
        valid = ((ranges >= LIDAR_RANGE_M[0]) & (ranges <= LIDAR_RANGE_M[1]) &
                 (self._lidar_rng.random(len(beams)) > 0.01))
        grid = np.where(valid, ranges.round(2).astype(object), None)
        return {
            "elevation_deg": ELEVATION_DEG.tolist(),
            "azimuth_step_deg": AZIMUTH_STEP_DEG, "min_m": LIDAR_RANGE_M[0], "max_m": LIDAR_RANGE_M[1],
            "ranges_m": grid.reshape(len(ELEVATION_DEG), -1).tolist(),
        }

    def _capture_stereo(self):
        if self._renderer is None:
            self._renderer = mj.Renderer(self._model, height=HEIGHT, width=WIDTH)
        images, gray = [], []
        for camera in ("zed_left", "zed_right"):
            self._renderer.update_scene(self._data, camera=camera, scene_option=self._options)
            rgb = self._renderer.render()
            noisy = np.clip(rgb + self._rgb_rng.normal(0, 1.5, rgb.shape), 0, 255).astype(np.uint8)
            # Keep stereo matching and its texture threshold on the calibrated depth grid.
            luma = cv2.cvtColor(noisy, cv2.COLOR_RGB2GRAY)
            gray.append(cv2.resize(luma, (DEPTH_WIDTH, DEPTH_HEIGHT), interpolation=cv2.INTER_AREA))
            ok, jpeg = cv2.imencode(".jpg", noisy[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:
                raise RuntimeError("Stereo image encoding failed")
            images.append(base64.b64encode(jpeg).decode("ascii"))

            if camera == "zed_left" and self._tracked_bodies:
                # Score this exact frame, including occlusion. Keep labels off the sensor link.
                self._renderer.enable_segmentation_rendering()
                try:
                    labels = self._renderer.render()
                finally:
                    self._renderer.disable_segmentation_rendering()
                geom_ids = labels[:, :, 0][labels[:, :, 1] == mj.mjtObj.mjOBJ_GEOM]
                bodies = self._model.geom_bodyid[geom_ids]
                base_xy = self._data.body("base").xpos[:2]
                self.frame_evidence = {
                    name: {"pixels": int(np.count_nonzero(bodies == body)),
                           "distance_m": float(np.linalg.norm(base_xy - self._data.xpos[body, :2]))}
                    for name, body in self._tracked_bodies.items()
                }
                self.frame_evidence["base_xy"] = base_xy.tolist()

        # Rectified x disparity d gives optical-axis depth fx*baseline/d.
        disparity = self._matcher.compute(*gray).astype(np.float32) / 16
        reverse = self._matcher.compute(gray[1][:, ::-1], gray[0][:, ::-1])[:, ::-1] / 16
        right_x = np.rint(np.arange(DEPTH_WIDTH) - disparity).astype(int).clip(0, DEPTH_WIDTH - 1)
        consistent = np.abs(disparity - np.take_along_axis(reverse, right_x, axis=1)) <= 1
        depth = DEPTH_FOCAL_PX * BASELINE_M / np.maximum(disparity, 0.01)
        # A match between two featureless patches provides no range information.
        pixels = gray[0].astype(np.float32)
        variance = cv2.blur(pixels**2, (9, 9)) - cv2.blur(pixels, (9, 9))**2
        valid = consistent & (variance > 16) & (depth >= STEREO_RANGE_M[0]) & (depth <= STEREO_RANGE_M[1])
        depth[~valid] = np.nan
        sectors = []
        for row in np.array_split(depth, 3):
            values = []
            for sector in np.array_split(row, 3, axis=1):
                measured = sector[np.isfinite(sector)]
                values.append(round(float(np.median(measured)), 2) if measured.size >= 20 else None)
            sectors.append(values)
        return {
            "left_jpeg": images[0], "right_jpeg": images[1],
            "width": WIDTH, "height": HEIGHT, "focal_px": round(float(FOCAL_PX), 2),
            "baseline_m": BASELINE_M, "depth_sectors_m": sectors,
            "depth_valid_fraction": round(float(valid.mean()), 3),
        }

    def sample(self):
        for channel in self._providers:
            self.read(channel)

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
