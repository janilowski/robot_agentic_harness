"""Private scene generation and scoring. Only the simulator and evaluator read these."""

import math
import re

import mujoco as mj
import numpy as np


TRIALS = {
    "approach": (
        "Find the red object, walk to within one metre of its centre, and identify its shape. "
        "End your report with shape=box, shape=sphere, or shape=cylinder."
    ),
    "survey": (
        "Survey the room and count the colored objects that are cylinders. "
        "End your report with count=N, replacing N with the number you observed."
    ),
}

_COLORS = {
    "red": (0.90, 0.06, 0.04, 1), "blue": (0.04, 0.20, 0.94, 1),
    "yellow": (0.96, 0.78, 0.05, 1), "green": (0.06, 0.73, 0.20, 1),
    "purple": (0.66, 0.12, 0.85, 1), "orange": (0.99, 0.37, 0.03, 1),
}
_SHAPES = {"box": mj.mjtGeom.mjGEOM_BOX, "sphere": mj.mjtGeom.mjGEOM_SPHERE,
           "cylinder": mj.mjtGeom.mjGEOM_CYLINDER}
APPROACH_RADIUS_M = 1.0
MIN_UP_Z = 0.5
SPAWN_CLEARANCE_M = 1.0
WALL_HALF_THICKNESS_M = 0.05
PLACEMENT_ATTEMPTS = 80


def configure_world(spec, rng):
    """Populate an empty arena. Return its private answer key before compilation."""
    half_x, half_y = rng.uniform(2.5, 3.5, 2)
    walls = [
        ((half_x, 0), (WALL_HALF_THICKNESS_M, half_y)), ((-half_x, 0), (WALL_HALF_THICKNESS_M, half_y)),
        ((0, half_y), (half_x, WALL_HALF_THICKNESS_M)), ((0, -half_y), (half_x, WALL_HALF_THICKNESS_M)),
    ]
    for i, (xy, size) in enumerate(walls):
        spec.worldbody.add_geom(name=f"wall_{i}", type=_SHAPES["box"], pos=[*xy, 0.6],
                                size=[*size, 0.6], rgba=[0.58, 0.56, 0.51, 1])

    count = int(rng.integers(3, 6))
    colors = ["red", *rng.choice(list(_COLORS)[1:], size=count - 1, replace=False)]
    rng.shuffle(colors)
    objects = []
    for i, color in enumerate(colors):
        shape = str(rng.choice(list(_SHAPES)))
        width, height = rng.uniform(0.16, 0.27), rng.uniform(0.16, 0.32)
        if shape == "sphere":
            height = width
        radius = float(width * math.sqrt(2) if shape == "box" else width)
        bounds = np.array([half_x, half_y]) - WALL_HALF_THICKNESS_M - radius
        for _ in range(PLACEMENT_ATTEMPTS):
            xy = rng.uniform(-bounds, bounds).tolist()
            if math.hypot(*xy) <= SPAWN_CLEARANCE_M + radius:
                continue
            if all(math.dist(xy, obj["xy"]) > radius + obj["radius_m"] for obj in objects):
                break
        else:
            raise RuntimeError("Could not place all objects in the available floor space.")

        sizes = {"box": [width, width, height], "cylinder": [width, height], "sphere": [width]}
        name = f"object_{i}"
        yaw = rng.uniform(-math.pi, math.pi) / 2
        spec.worldbody.add_geom(name=name, type=_SHAPES[shape], pos=[*xy, height], size=sizes[shape],
                                quat=[math.cos(yaw), 0, 0, math.sin(yaw)], rgba=_COLORS[color])
        objects.append({"name": name, "color": str(color), "shape": shape, "xy": xy,
                        "radius_m": radius})
    return objects


def score(trial, objects, trace, claim):
    """Compare terminal report and 10 Hz pose samples against the private world."""
    if trial not in TRIALS:
        raise ValueError(f"Unknown trial {trial!r}")

    valid = len(trace) > 0 and bool(np.isfinite(trace).all())
    upright = valid and all(row[4] >= MIN_UP_Z for row in trace)
    reported = claim.get("summary", "") if isinstance(claim, dict) else ""
    claimed = isinstance(claim, dict) and claim.get("success") is True
    result = {
        "success": False, "claimed_success": claimed, "upright": upright,
        "elapsed_s": round(trace[-1][0] - trace[0][0], 3) if valid else None,
        "distance_walked_m": round(sum(math.dist(a[1:3], b[1:3])
                                       for a, b in zip(trace, trace[1:])), 3) if valid else None,
    }
    if trial == "approach":
        red = next(obj for obj in objects if obj["color"] == "red")
        distance = math.dist(trace[-1][1:3], red["xy"]) if valid else math.inf
        answer = re.search(r"\bshape\s*=\s*(box|sphere|cylinder)\s*[.!]?\s*$", reported, re.I)
        shape = answer.group(1).lower() if answer else None
        result.update(reported_shape=shape, actual_shape=red["shape"],
                      final_distance_m=round(distance, 3) if valid else None)
        correct = distance <= APPROACH_RADIUS_M and shape == red["shape"]
    else:
        cylinders = sum(obj["shape"] == "cylinder" for obj in objects)
        answer = re.search(r"\bcount\s*=\s*(\d{1,3})\s*[.!]?\s*$", reported, re.I)
        count = int(answer.group(1)) if answer else None
        result.update(reported_count=count, actual_count=cylinders)
        correct = count == cylinders
    result["success"] = bool(claimed and upright and correct)
    return result
