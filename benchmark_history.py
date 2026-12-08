"""Archive benchmark reports and compare measurements across runs."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_DIR = ROOT / "experiments" / "history"
RUNTIME_FILES = (
    "*.py", "*.xml", "*.sb", "pyproject.toml", "uv.lock", "assets/go2/**/*", "assets/policy/**/*",
    "assets/university/*.xml", "assets/university/textures/**/*",
)


def run_metadata():
    started_at = datetime.now(UTC).isoformat()
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT, text=True,
                                         stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None

    # Hash the working files as executed, including unstaged and untracked code.
    digest = hashlib.sha256()
    paths = (path for pattern in RUNTIME_FILES for path in ROOT.glob(pattern) if path.is_file())
    for path in sorted(paths):
        digest.update(os.fsencode(path.relative_to(ROOT)) + b"\0")
        with path.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return {"started_at": started_at, "commit": commit, "source_sha256": digest.hexdigest()}


def save_run(directory, report):
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.fromisoformat(report["started_at"]).astimezone(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    fd, name = tempfile.mkstemp(dir=directory, prefix=f"run-{stamp}-", suffix=".tmp")
    pending = Path(name)
    destination = pending.with_suffix(".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(report, stream, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
            stream.write("\n")
        # Publish only complete records. An existing report can never be replaced.
        os.link(pending, destination)
    finally:
        pending.unlink(missing_ok=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--mode", required=True, help="model name or offline")
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    runs = []
    for path in sorted(args.directory.glob("run-????????T??????.??????Z-*.json")):
        try:
            record = json.loads(path.read_bytes())
        except (OSError, ValueError) as exc:
            parser.error(f"{path}: {exc}")
        if (record.get("trial"), record.get("seed"), record.get("mode")) == (args.trial, args.seed, args.mode):
            runs.append(record)
    if not runs:
        print("No matching benchmark runs.")
        return

    table = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    table.writerow(("started_at", "commit/source", "scene", "criterion", "unit", "direction", "target", "tolerance",
                    "value", "deviation", "excess", "change_in_deviation", "result", "reasons"))
    previous = {}
    for run in sorted(runs, key=lambda row: row["started_at"]):
        evaluation = run.get("evaluation", {})
        reasons = [*evaluation.get("failure_reasons", [])]
        if run.get("error"):
            reasons.append(run["error"])
        revision = (run.get("commit") or "unknown")[:12] + "/" + run["source_sha256"][:12]
        for name, metric in sorted(evaluation.get("metrics", {}).items()) or [("-", {})]:
            definition = tuple(metric.get(k) for k in ("unit", "direction", "target", "tolerance"))
            key = (run["scene"], name, *definition)
            deviation = metric.get("deviation")
            delta = None
            if deviation is not None:
                if key in previous:
                    delta = round(deviation - previous[key], 12)
                previous[key] = deviation
            row = (run["started_at"], revision, run["scene"], name, *definition, metric.get("value"), deviation,
                   metric.get("excess"), delta, "pass" if evaluation.get("success") else "fail", ", ".join(reasons))
            table.writerow("-" if x is None else x for x in row)


if __name__ == "__main__":
    main()
