"""Operate a sensor-only Go2 agent in an isolated simulated room."""

import argparse
import base64
import json
import os
import secrets
import selectors
import sys
import tempfile
import threading
import time
from contextlib import ExitStack
from pathlib import Path

# Linux uses software EGL. MuJoCo selects native CGL on macOS.
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", ORT_DISABLE_TELEMETRY="1")
if sys.platform == "linux":
    os.environ.update(LP_NUM_THREADS="2", LIBGL_ALWAYS_SOFTWARE="true", DRI_NO_MSAA="1",
                      MUJOCO_GL="egl", EGL_PLATFORM="surfaceless")
from benchmark_history import DEFAULT_DIR, run_metadata, save_run
from evaluation import LAB_TARGETS, TRIALS, score
from isolation import start_agent
from planner import DEFAULT_MODEL
from world import ARENA, PERIOD, SCENES, World

MAX_MESSAGES = 9000
WALL_TIMEOUT_S = 480


def viewer_callback(stack, world):
    import glfw
    import mujoco.viewer

    if sys.platform != "darwin":
        if not glfw.init():
            raise RuntimeError("The viewer needs a desktop display. Use --headless here.")
        glfw.window_hint(glfw.SCALE_FRAMEBUFFER, glfw.FALSE)
    existing = set(threading.enumerate())
    viewer = mujoco.viewer.launch_passive(world.model, world.data, show_left_ui=False, show_right_ui=False)
    if sys.platform != "darwin":
        # mjpython runs the viewer on Cocoa's native main thread.
        for thread in set(threading.enumerate()) - existing:
            stack.callback(thread.join)
    stack.enter_context(viewer)
    with viewer.lock():
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = world.model.body("base").id
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 2.15, -18, 115
        viewer.cam.lookat[:] = world.data.body("base").xpos
    next_frame = time.monotonic()

    def sync():
        nonlocal next_frame
        if not viewer.is_running():
            raise RuntimeError("Viewer closed.")
        viewer.sync(state_only=True)
        now = time.monotonic()
        next_frame = max(next_frame + PERIOD, now)
        time.sleep(next_frame - now)

    return sync


def run_trial(mission, seed, offline, headless, trial=None, scene=None, *, frames_dir=None):
    metadata = run_metadata() if trial else {}
    world = None
    run_frames = None
    frame_number = 0
    finish = {"claim": None, "actions": [], "usage": {}, "error": "Agent exited without a report."}
    deadline = time.monotonic() + WALL_TIMEOUT_S
    try:
        with ExitStack() as stack:
            required_scene = "university" if trial in LAB_TARGETS else ARENA
            if scene is None:
                scene = required_scene
            if trial and scene != required_scene:
                raise ValueError(f"This benchmark requires --scene {required_scene}.")
            if frames_dir is not None:
                # Give each run its own folder, including repeated runs with the same seed.
                frames_dir.mkdir(parents=True, exist_ok=True)
                run_frames = Path(tempfile.mkdtemp(prefix="run-", dir=frames_dir))
            world = World(seed, scene, trial)
            stack.callback(world.close)
            worker = stack.enter_context(start_agent(offline))

            def close_worker():
                try:
                    if worker.poll() is None:
                        worker.kill()
                    worker.wait(timeout=5)
                finally:
                    worker.stdin.close()
                    worker.stdout.close()

            stack.callback(close_worker)
            reader = stack.enter_context(selectors.DefaultSelector())
            writer = stack.enter_context(selectors.DefaultSelector())
            reader.register(worker.stdout, selectors.EVENT_READ)
            writer.register(worker.stdin, selectors.EVENT_WRITE)
            os.set_blocking(worker.stdout.fileno(), False)
            os.set_blocking(worker.stdin.fileno(), False)

            def wait_for_io(selector):
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise TimeoutError("Trial exceeded the wall-clock budget.")

            def send(payload):
                data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                pending = memoryview(data.encode() + b"\n")
                while pending:
                    wait_for_io(writer)
                    try:
                        written = os.write(worker.stdin.fileno(), pending)
                    except BlockingIOError:
                        continue
                    pending = pending[written:]

            # A ready pipe can contain half a line, or several complete lines.
            buffer = bytearray()

            def receive():
                limit = 128 * 1024
                while (end := buffer.find(b"\n")) < 0:
                    if len(buffer) >= limit:
                        raise ValueError("Oversized worker message.")
                    wait_for_io(reader)
                    try:
                        chunk = os.read(worker.stdout.fileno(), limit - len(buffer))
                    except BlockingIOError:
                        continue
                    if not chunk:
                        raise EOFError("Agent exited without a complete report.")
                    buffer.extend(chunk)
                request = json.loads(buffer[:end])
                del buffer[:end + 1]
                return request

            send({"offline": offline, "mission": mission})
            show_step = None
            for _ in range(MAX_MESSAGES):
                request = receive()
                if set(request) != {"channel", "argument"}:
                    raise ValueError("Invalid instrument request.")
                channel, arg = request["channel"], request["argument"]
                if channel == "finish":
                    finish = {key: arg[key] for key in finish}
                    send({"ok": True})
                    status = worker.wait(timeout=min(10, max(0, deadline - time.monotonic())))
                    if status and not finish["error"]:
                        finish["error"] = f"Agent exited with status {status}."
                    break
                try:
                    reply = world.exchange(channel, arg)
                except ValueError:
                    # Driver errors may contain private scene paths or object names.
                    reply = {"fault": "Instrument request failed or exceeded its limits."}
                if run_frames is not None and channel == "stereo" and "left_jpeg" in reply:
                    frame_number += 1
                    frame = run_frames / f"{frame_number:03d}-{reply['time_s']:.3f}s.jpg"
                    frame.write_bytes(base64.b64decode(reply["left_jpeg"], validate=True))
                send(reply)
                if channel == "step" and not headless and world.ticks >= round(1 / PERIOD):
                    if show_step is None:
                        show_step = viewer_callback(stack, world)
                    show_step()
            else:
                raise RuntimeError("Instrument message budget reached.")
    except Exception as exc:
        # Only the supervisor sees failures from constructing or operating the world.
        finish["error"] = f"{type(exc).__name__}: {exc}"

    report = {"scene": scene, "seed": seed, "mode": "offline" if offline else os.getenv("OPENAI_MODEL", DEFAULT_MODEL),
              "mission": mission, "sim_seconds": round(world.data.time, 3) if world is not None else 0.0, **finish}
    if run_frames is not None:
        report["frames_dir"] = str(run_frames)
    if trial:
        report.update(metadata, trial=trial)
        report["evaluation"] = {"success": False, "metrics": {}, "failure_reasons": []}
        if world is not None:
            try:
                report["evaluation"] = score(trial, world.objects, world.trace, finish["claim"],
                                             finish["actions"], world.camera_views)
            except Exception as exc:
                report["error"] = report["error"] or f"Evaluation failed: {exc}"
        if report["error"]:
            report["evaluation"]["success"] = False
            report["evaluation"]["failure_reasons"].append("run_error")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("mission", nargs="?", help="free-form natural-language mission")
    source.add_argument("--trial", choices=TRIALS, help="independently scored benchmark")
    parser.add_argument("--scene", choices=SCENES, help="simulation room (defaults to the trial's room)")
    parser.add_argument("--seed", type=int, help="replay a private layout and sensor noise")
    parser.add_argument("--offline", action="store_true", help="run a reactive no-key sensor check")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--report", type=Path, help="save a JSON trial record after the agent exits")
    parser.add_argument("--history-dir", type=Path, default=DEFAULT_DIR,
                        help="directory for automatic benchmark history (default: experiments/history)")
    parser.add_argument("--frames-dir", type=Path, help="save observed camera JPEGs in a new run folder here")
    args = parser.parse_args()
    if args.scene is None:
        args.scene = "university" if args.trial in LAB_TARGETS else ARENA
    if not args.offline and not os.getenv("OPENAI_API_KEY"):
        parser.error("Use uv run --env-file .env demo.py or set OPENAI_API_KEY.")
    if args.seed is not None and args.seed < 0:
        parser.error("Choose a nonnegative seed.")
    if args.offline and args.mission is not None:
        parser.error("--offline runs an instrument check. Supply a mission in live mode.")
    if args.mission is not None and (not args.mission.strip() or len(args.mission) > 2000):
        parser.error("Use a nonempty mission of at most 2,000 characters.")

    # mjpython hosts Cocoa on the main thread and sets MJPYTHON_BIN on entry.
    if sys.platform == "darwin" and not args.headless and not os.getenv("MJPYTHON_BIN"):
        launcher = Path(sys.executable).with_name("mjpython")
        os.execv(launcher, [str(launcher), *sys.argv])

    trial = args.trial
    if not args.offline and args.scene == ARENA and args.mission is None and trial is None:
        trial = "approach"
    mission = TRIALS[trial] if trial else args.mission
    if mission is None:
        mission = "Offline reactive instrument check." if args.offline else "Explore the room and describe what you see."
    seed = args.seed
    if seed is None:
        seed = 42 if args.offline else secrets.randbits(63)
    if args.report:
        try:
            # Check writability before spending tokens without truncating the previous report.
            args.report.open("a").close()
        except OSError as exc:
            parser.error(f"--report: {exc}")
    if trial:
        try:
            args.history_dir.mkdir(parents=True, exist_ok=True)
            # Detect unwritable history before the first model call.
            with tempfile.TemporaryFile(dir=args.history_dir):
                pass
        except OSError as exc:
            parser.error(f"--history-dir: {exc}")

    result = run_trial(mission, seed, args.offline, args.headless, trial, args.scene, frames_dir=args.frames_dir)
    write_errors = []
    if trial:
        try:
            path = save_run(args.history_dir, result)
            print(f"Benchmark history: {path}", file=sys.stderr)
        except OSError as exc:
            write_errors.append(f"Could not save benchmark history: {exc}")
    if args.report:
        try:
            args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        except OSError as exc:
            write_errors.append(f"Could not save report to {args.report}: {exc}")
    if write_errors:
        print(json.dumps(result, indent=2, allow_nan=False))
        sys.exit("\n".join(write_errors))
    print(json.dumps({k: v for k, v in result.items() if k != "actions"}, indent=2))
    if result["error"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
