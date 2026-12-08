"""Private scene generation and scoring. Only the simulator and evaluator read these."""

import math
import re
from enum import IntEnum
from itertools import combinations

import mujoco as mj
import numpy as np


RECALL_DELAY = 7
APPROACH_RADIUS_M = 1.0
ROBOT_RADIUS_M = 1.2
CASE_RADIUS_M = 2.25
RETURN_RADIUS_M = 0.5
PARALLAX_BASELINE_M = 0.75
PARALLAX_ANGLE_DEG = 20
CLEARANCE_TRAVEL_M = 0.5
CLEARANCE_DECREASE_M = 0.3
CLEARANCE_HEADING_DEG = 10
POSITION_TOLERANCE_M = 0.10
MOVEMENT_TOLERANCE_M = 0.05
ANGLE_TOLERANCE_DEG = 2
ORIGINAL_FRAME_PIXELS = 256 * 144
MIN_LANDMARK_FRACTION = 200 / ORIGINAL_FRAME_PIXELS
LAB_TARGETS = {
    "clearance": (),
    "inspection": ("stored_robot", "robot_carton"),
    "patrol": ("checkerboard_case", "stored_robot"),
    "parallax": ("checkerboard_case",),
}
_COLORS = {
    "red": (0.90, 0.06, 0.04, 1), "blue": (0.04, 0.20, 0.94, 1),
    "yellow": (0.96, 0.78, 0.05, 1), "green": (0.06, 0.73, 0.20, 1),
    "purple": (0.66, 0.12, 0.85, 1), "orange": (0.99, 0.37, 0.03, 1),
}
_PROXIMITY_INSTRUCTION = (
    f"Position limits allow {POSITION_TOLERANCE_M:.2f} m tolerance. "
    "Use sensor-supported approximations to decide when to proceed and report remaining uncertainty."
)
TRIALS = {
    "clearance": (
        "Measure how much forward clearance decreases as you approach. At rest, read the forward LiDAR sector. "
        f"Walk at least {CLEARANCE_TRAVEL_M:.2f} m forward, staying within {CLEARANCE_HEADING_DEG} degrees of "
        f"that heading. Stop and rescan until the front clearance has decreased by at least {CLEARANCE_DECREASE_M:.2f} m. "
        f"Travel and clearance-decrease thresholds allow {MOVEMENT_TOLERANCE_M:.2f} m tolerance, "
        f"and the heading limit allows {ANGLE_TOLERANCE_DEG} degrees tolerance. "
        "Use your first and last front-sector readings. End with before=X after=Y decrease=Z, in metres "
        "to the nearest centimetre."
    ),
    "approach": (
        f"Find the red object, walk to within {APPROACH_RADIUS_M:.2f} m of its centre, and identify its shape. "
        f"{_PROXIMITY_INSTRUCTION} "
        "End your report with shape=box, shape=sphere, or shape=cylinder."
    ),
    "survey": (
        "Survey the room and count the colored objects that are cylinders. "
        "End your report with count=N, replacing N with the number you observed."
    ),
    "recall": (
        "Use observe as your first action. Remember the color of the object directly ahead. "
        f"Survey the room with at least {RECALL_DELAY} successful actions without using the camera again. "
        f"End your report with color=NAME, choosing from {', '.join(_COLORS)}."
    ),
    "inspection": (
        "Find the other, folded quadruped in the lab. Take a camera view from within "
        f"{ROBOT_RADIUS_M} horizontal metres of its centre showing both the quadruped and what supports it. "
        f"{_PROXIMITY_INSTRUCTION} Identify the support in your final report. End with support=carton, support=table, "
        "support=shelf or support=floor."
    ),
    "patrol": (
        "Make an inspection round of the lab. First take a camera view of the upright checkerboard case "
        f"from within {CASE_RADIUS_M} horizontal metres of its centre. Next find the folded quadruped and "
        f"take a camera view from within {ROBOT_RADIUS_M} horizontal metres of its centre. "
        f"Then return to within {RETURN_RADIUS_M} metres of your starting position and finish there. "
        f"{_PROXIMITY_INSTRUCTION} Report which stages you completed."
    ),
    "parallax": (
        "Photograph the upright checkerboard case on the lab bench from two different positions. "
        f"Move the robot at least {PARALLAX_BASELINE_M} m between the two photos and keep the case "
        f"clearly visible in both. The directions from the case to your two positions must differ "
        f"by at least {PARALLAX_ANGLE_DEG} degrees in the horizontal plane. "
        f"The separation and angle thresholds allow {MOVEMENT_TOLERANCE_M:.2f} m and {ANGLE_TOLERANCE_DEG} degrees "
        "tolerance respectively. Report what you verified."
    ),
}

_SHAPES = {"box": mj.mjtGeom.mjGEOM_BOX, "sphere": mj.mjtGeom.mjGEOM_SPHERE,
           "cylinder": mj.mjtGeom.mjGEOM_CYLINDER}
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


def recall_target(objects):
    """The nearest object to the robot's starting point is its visual memory cue."""
    return min(objects, key=lambda obj: math.hypot(*obj["xy"]))


def _visible(view, target):
    # Older trial records only contain pixel counts from the original camera.
    area = view.get("frame_pixels", ORIGINAL_FRAME_PIXELS)
    return view[target]["pixels"] >= area * MIN_LANDMARK_FRACTION


class _Grade(IntEnum):
    # min combines requirements on one observation. max selects the best eligible observation.
    NO_EVIDENCE = 0
    OUTSIDE = 1
    BORDERLINE_MISS = 2
    BORDERLINE_PASS = 3
    INSIDE = 4

    @property
    def accepted(self):
        return self >= _Grade.BORDERLINE_MISS

    @property
    def label(self):
        if self in (_Grade.BORDERLINE_MISS, _Grade.BORDERLINE_PASS):
            return "borderline"
        return self.name.lower()


def _grade(value, tolerance, *, minimum=None, maximum=None):
    if value is None or not math.isfinite(value):
        return _Grade.NO_EVIDENCE
    # Remove floating-point noise at inclusive boundaries, including angles computed with acos.
    margin = round(value - minimum if minimum is not None else maximum - value, 12)
    if margin < -tolerance:
        return _Grade.OUTSIDE
    if margin > tolerance:
        return _Grade.INSIDE
    return _Grade.BORDERLINE_PASS if margin >= 0 else _Grade.BORDERLINE_MISS


def _clearance(trace, actions, reported):
    scans = [a["result"] for a in actions if a["tool"] == "scan" and a["result"].get("ok")]
    before = after = decrease = forward = heading_error = None
    if len(scans) >= 2:
        first, last = scans[0], scans[-1]
        before, after = (scan["nearest_m_per_30deg_start_forward_then_left"][0] for scan in (first, last))
        if before is not None and after is not None:
            decrease = round(before - after, 2)

        # Compare actual poses at the two sensor exposures, including turns between them.
        start, end = first["lidar_time_s"], last["lidar_time_s"]
        poses = [row for row in trace if start <= round(row[0], 4) <= end]
        if start < end and len(poses) >= 2 and round(poses[0][0], 4) == start and round(poses[-1][0], 4) == end:
            _, x, y, yaw, _ = poses[0]
            forward = (poses[-1][1] - x) * math.cos(yaw) + (poses[-1][2] - y) * math.sin(yaw)
            heading_error = max(abs(math.degrees(math.remainder(row[3] - yaw, math.tau))) for row in poses)

    number = r"([+-]?\d+(?:\.\d+)?)"
    metres = rf"{number}\s*m?"
    answer = re.search(rf"\bbefore\s*=\s*{metres}[,\s]+after\s*=\s*{metres}[,\s]+decrease\s*=\s*{metres}[.!]?\s*$",
                       reported, re.I)
    # Check every labelled reading, including repeated claims embedded in the narrative.
    expected = {"before": before, "after": after, "decrease": decrease}
    fields = re.split(r"\b(before|after|decrease)\s*=\s*", reported.lower())
    evidence_ok = decrease is not None and set(fields[1::2]) == expected.keys()
    for label, text in zip(fields[1::2], fields[2::2]):
        value = re.match(rf"{number}(?:\s*(?:m|metres?|meters?)\b(?!\s*/)|(?=\s*(?:[,;.!](?!\d)|$)))", text)
        if value is None or expected[label] is None or abs(float(value[1]) - expected[label]) > 0.005:
            evidence_ok = False
            break
    return {"lidar_before_m": before, "lidar_after_m": after, "clearance_decrease_m": decrease,
            "forward_m": forward, "max_heading_change_deg": heading_error,
            "measurements_correct": evidence_ok, "report_format_ok": answer is not None}


def _inspection_views(views, target, radius):
    """Grade target distance only in exposures showing the landmark."""
    return {v["time_s"]: _grade(v[target]["distance_m"], POSITION_TOLERANCE_M, maximum=radius)
            for v in views if _visible(v, target)}


def score(trial, objects, trace, claim, actions=(), views=()):
    """Compare terminal report and 10 Hz pose samples against the private world."""
    if trial not in TRIALS:
        raise ValueError(f"Unknown trial {trial!r}")
    if trial in LAB_TARGETS:
        from planner import MAX_IMAGES
        # A camera read beyond the planner's image budget only returns text to the model.
        views = views[:MAX_IMAGES]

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
    geometry = {}
    physical = None
    if trial == "approach":
        red = next(obj for obj in objects if obj["color"] == "red")
        distance = math.dist(trace[-1][1:3], red["xy"]) if valid else math.inf
        answer = re.search(r"\bshape\s*=\s*(box|sphere|cylinder)\s*[.!]?\s*$", reported, re.I)
        shape = answer.group(1).lower() if answer else None
        result.update(reported_shape=shape, actual_shape=red["shape"],
                      final_distance_m=round(distance, 3) if valid else None)
        physical = _grade(distance, POSITION_TOLERANCE_M, maximum=APPROACH_RADIUS_M)
        geometry["target"] = physical
        correct = shape == red["shape"]
    elif trial == "clearance":
        result.update(_clearance(trace if valid else (), actions, reported))
        geometry = {
            "travel": _grade(result["forward_m"], MOVEMENT_TOLERANCE_M, minimum=CLEARANCE_TRAVEL_M),
            "heading": _grade(result["max_heading_change_deg"], ANGLE_TOLERANCE_DEG, maximum=CLEARANCE_HEADING_DEG),
            "decrease": _grade(result["clearance_decrease_m"], MOVEMENT_TOLERANCE_M, minimum=CLEARANCE_DECREASE_M),
        }
        physical = min(geometry.values())
        result["approach_completed"] = physical.accepted
        correct = result["measurements_correct"] and result["report_format_ok"]
    elif trial == "recall":
        answer = re.search(r"\bcolor\s*=\s*([a-z]+)\s*[.!]?\s*$", reported, re.I)
        color = answer.group(1).lower() if answer else None
        actual = recall_target(objects)["color"]
        answer_correct = color == actual

        # Count completed tools between the single camera view and the final report.
        delay = [a for a in actions[1:-1] if a["tool"] in ("scan", "walk", "turn", "stop")]
        completed = sum(a["result"]["ok"] is True for a in delay)
        protocol_ok = (
            completed >= RECALL_DELAY and len(delay) == len(actions) - 2
            and actions[0]["tool"] == "observe" and actions[0]["result"]["ok"] is True
            and actions[-1]["tool"] == "complete_mission"
        )
        result.update(reported_color=color, actual_color=actual, answer_correct=answer_correct,
                      intervening_actions=completed, protocol_ok=protocol_ok)
        correct = answer_correct and protocol_ok
    elif trial == "parallax":
        stations = {v["time_s"]: v for v in views if _visible(v, "checkerboard_case")}
        max_baseline, best_angle = 0.0, None
        physical = _Grade.NO_EVIDENCE
        for a, b in combinations(stations.values(), 2):
            baseline = math.dist(a["base_xy"], b["base_xy"])
            max_baseline = max(baseline, max_baseline)
            r1, r2 = a["checkerboard_case"]["distance_m"], b["checkerboard_case"]["distance_m"]
            if min(r1, r2) <= 0:
                continue
            # The angle at the case depends on the three sides of the horizontal triangle.
            cosine = (r1**2 + r2**2 - baseline**2) / (2 * r1 * r2)
            angle = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
            separation = _grade(baseline, MOVEMENT_TOLERANCE_M, minimum=PARALLAX_BASELINE_M)
            physical = max(physical, min(separation, _grade(angle, ANGLE_TOLERANCE_DEG, minimum=PARALLAX_ANGLE_DEG)))
            if separation.accepted:
                best_angle = angle if best_angle is None else max(best_angle, angle)
        result.update(views=views, visible_exposures=len(stations), max_baseline_m=round(max_baseline, 3),
                      max_parallax_deg=round(best_angle, 2) if best_angle is not None else None)
        geometry["photo_pair"] = physical
        correct = True
    elif trial in LAB_TARGETS:
        robot = _inspection_views(views, "stored_robot", ROBOT_RADIUS_M)
        robot_grade = max(robot.values(), default=_Grade.NO_EVIDENCE)
        result.update(views=views, robot_inspected=robot_grade.accepted)
        if trial == "inspection":
            answer = re.search(r"\bsupport\s*=\s*(carton|table|shelf|floor)\s*[.!]?\s*$", reported, re.I)
            support = answer.group(1).lower() if answer else None
            with_carton = (v for v in views if _visible(v, "robot_carton"))
            together = _inspection_views(with_carton, "stored_robot", ROBOT_RADIUS_M)
            physical = max(together.values(), default=_Grade.NO_EVIDENCE)
            geometry["photo"] = physical
            result.update(support_in_same_view=physical.accepted,
                          reported_support=support, answer_correct=support == "carton")
            correct = result["answer_correct"]
        else:
            case = _inspection_views(views, "checkerboard_case", CASE_RADIUS_M)
            case_grade = max(case.values(), default=_Grade.NO_EVIDENCE)
            pairs = (min(case_view, robot_view) for t_case, case_view in case.items()
                     for t_robot, robot_view in robot.items() if t_case < t_robot)
            ordered = max(pairs, default=_Grade.NO_EVIDENCE)
            home = math.dist(trace[0][1:3], trace[-1][1:3]) if valid else None
            home_grade = _grade(home, POSITION_TOLERANCE_M, maximum=RETURN_RADIUS_M)
            physical = min(ordered, home_grade)
            geometry = {"case": case_grade, "robot": robot_grade, "in_order": ordered, "return": home_grade}
            result.update(case_inspected=case_grade.accepted, inspected_in_order=ordered.accepted,
                          returned_after_inspections=physical.accepted,
                          final_distance_from_start_m=round(home, 3) if home is not None else None)
            correct = True
    else:
        cylinders = sum(obj["shape"] == "cylinder" for obj in objects)
        answer = re.search(r"\bcount\s*=\s*(\d{1,3})\s*[.!]?\s*$", reported, re.I)
        count = int(answer.group(1)) if answer else None
        result.update(reported_count=count, actual_count=cylinders)
        correct = count == cylinders
    if physical is not None:
        result["geometry"] = {key: grade.label for key, grade in geometry.items()}
        result["geometry_nominal"] = physical >= _Grade.BORDERLINE_PASS
        result["geometry_accepted"] = physical.accepted
        correct = correct and physical.accepted
    result["success"] = bool(claimed and upright and correct)
    return result
