"""Trusted MuJoCo plant, motor servos, instruments and private pose recorder."""

import math
from pathlib import Path

import mujoco as mj
import numpy as np

from evaluation import LAB_TARGETS, configure_world, recall_target
from locomotion import KP, KD, LEGS, MAX_TORQUE, PERIOD, REST
from rig import Rig, configure_rig

MAX_SECONDS = 75
ROOT = Path(__file__).resolve().parent
ARENA = "arena"
SCENES = {ARENA: "scene.xml", "university": "university.xml"}


class World:
    def __init__(self, seed, scene=ARENA, trial=None):
        layout, noise = np.random.SeedSequence(seed).spawn(2)
        rng = np.random.default_rng(layout)
        spec = mj.MjSpec.from_file(str(ROOT / SCENES[scene]))
        configure_rig(spec)
        self.objects = configure_world(spec, rng) if scene == ARENA else []
        self.model = model = spec.compile()
        self.data = d = mj.MjData(model)
        names = [f"{leg}_{part}" for leg in LEGS for part in ("hip", "thigh", "calf")]
        ids = [model.joint(name + "_joint").id for name in names]
        model.dof_damping[model.jnt_dofadr[ids]] = 0
        model.dof_frictionloss[model.jnt_dofadr[ids]] = 0
        self._limits = model.jnt_range[ids]
        self._motors = [model.actuator(name).id for name in names]
        self._substeps = round(PERIOD / model.opt.timestep)
        d.qpos[2] = 0.4
        if scene == ARENA:
            if trial == "recall":
                x, y = recall_target(self.objects)["xy"]
                yaw = math.atan2(y, x)
            else:
                yaw = rng.uniform(-math.pi, math.pi)
            d.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        d.qpos[model.jnt_qposadr[ids]] = REST
        mj.mj_forward(model, d)
        self._rig = Rig(model, d, int(noise.generate_state(1)[0]), tracked_bodies=LAB_TARGETS.get(trial, ()))
        self.camera_views = []
        self.trace = []
        self._record()
        self.ticks = 0

    def _record(self):
        rotation = self.data.body("base").xmat
        self.trace.append([float(self.data.time), *self.data.qpos[:2].tolist(),
                           math.atan2(rotation[3], rotation[0]), float(rotation[8])])

    def exchange(self, channel, argument):
        if channel == "step":
            return self._step(argument)
        if argument is not None:
            raise ValueError("This sensor takes no arguments.")
        packet = self._rig.read(channel)
        if channel == "stereo" and self._rig.frame_evidence:
            self.camera_views.append({"time_s": packet["time_s"], "frame_pixels": packet["width"] * packet["height"],
                                      **self._rig.frame_evidence})
        return packet

    def _step(self, argument):
        if self.ticks >= round(MAX_SECONDS / PERIOD):
            raise ValueError("Simulation time budget reached.")
        if not isinstance(argument, list) or len(argument) != 12 or not all(
            type(x) in (float, int) and math.isfinite(x) and abs(x) <= 8 for x in argument
        ):
            raise ValueError("Expected twelve finite joint targets in radians.")
        target = np.clip(argument, *self._limits.T)
        for _ in range(self._substeps):
            q, dq = self._rig.encoders()
            self.data.ctrl[self._motors] = np.clip(KP * (target - q) - KD * dq, -MAX_TORQUE, MAX_TORQUE)
            mj.mj_step(self.model, self.data)
        self.ticks += 1
        self._rig.sample()
        if self.ticks % 5 == 0:
            self._record()
        return self._rig.proprio()

    def close(self):
        if self.trace[-1][0] != self.data.time:
            self._record()
        self._rig.close()
