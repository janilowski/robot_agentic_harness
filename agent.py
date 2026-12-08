"""Unprivileged worker. Standard input/output carry the instrument protocol only."""

import hashlib
import json
import sys

from planner import SKILLS, run_mission
from skills import Skills


def exchange(channel, argument):
    print(json.dumps({"channel": channel, "argument": argument}, allow_nan=False), flush=True)
    line = sys.stdin.buffer.readline(256 * 1024)
    if not line.endswith(b"\n"):
        raise RuntimeError("Instrument link lost.")
    reply = json.loads(line)
    if "fault" in reply:
        raise RuntimeError(reply["fault"])
    return reply


def main():
    boot = json.loads(sys.stdin.buffer.readline(16384))
    actions, usage = [], {}
    robot = None
    error = None
    try:
        robot = Skills(exchange)
        tools = {name: getattr(robot, name) for name in SKILLS}

        def record(name, args, result, note=None):
            reading = {k: v for k, v in result.items() if k != "image_jpeg"}
            if "image_jpeg" in result:
                reading["image_sha256"] = hashlib.sha256(result["image_jpeg"]).hexdigest()
            action = {"tool": name, "args": args, "result": reading}
            if note is not None:
                action["note"] = note
            actions.append(action)
            print(f"{name} {json.dumps(args)} | {reading.get('error', reading.get('status', 'ok'))}", file=sys.stderr, flush=True)

        def dispatch(name, args):
            result = tools[name](**args)
            if boot["offline"]:
                record(name, args, result)
            return result

        if boot["offline"]:
            # Deterministic reactive instrument check. No language interpretation.
            for _ in range(3):
                scan = dispatch("scan", {})["nearest_m_per_30deg_start_forward_then_left"]
                dispatch("observe", {})
                if scan[0] is not None and scan[0] > 1.15:
                    dispatch("walk", {"speed_m_s": 0.4, "seconds": 1})
                else:
                    side = 1 if (scan[3] or 0) > (scan[9] or 0) else -1
                    dispatch("turn", {"degrees": side * 65})
            dispatch("complete_mission", {"success": False, "summary": "Offline sensor check; no language model."})
        else:
            run_mission(boot["mission"], dispatch, usage=usage, record=record)
    except (RuntimeError, ValueError) as exc:
        error = str(exc)
    except Exception as exc:
        # Never put SDK request bodies or authentication headers on the protocol.
        error = f"{type(exc).__name__} (status {getattr(exc, 'status_code', 'unavailable')})"
    exchange("finish", {"claim": robot.claim if robot else None, "actions": actions,
                        "usage": usage, "error": error})


if __name__ == "__main__":
    main()
