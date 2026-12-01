"""Start the sensor-only agent in a separate Linux filesystem and PID namespace."""

import os
from pathlib import Path
import ssl
import subprocess
import sys
import sysconfig

ROOT = Path(__file__).resolve().parent
AGENT_FILES = ("agent.py", "skills.py", "planner.py", "locomotion.py")


def _sandbox_command():
    venv = Path(sys.prefix)
    if venv == Path(sys.base_prefix):
        raise RuntimeError("Run the demo in its locked uv virtual environment.")
    cmd = [
        "bwrap", "--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-uts",
        "--die-with-parent", "--new-session", "--cap-drop", "ALL",
        "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--ro-bind", str(venv), "/venv",
    ]
    base = Path(sys.base_prefix)
    if not base.is_relative_to("/usr"):
        cmd += ["--ro-bind", str(base), str(base)]

    # Hide the simulator bindings, even though the same venv serves the supervisor.
    packages = Path(sysconfig.get_path("purelib"))
    guest = Path("/venv") / packages.relative_to(venv)
    cmd += ["--tmpfs", str(guest)]
    for dependency in sorted(packages.iterdir()):
        if not dependency.name.startswith("mujoco"):
            cmd += ["--ro-bind", str(dependency), str(guest / dependency.name)]

    for config in ("/etc/resolv.conf", "/etc/hosts", "/etc/ld.so.cache"):
        if Path(config).is_file():
            cmd += ["--ro-bind", str(Path(config).resolve()), config]
    ca_file = ssl.get_default_verify_paths().openssl_cafile
    for bundle in (Path(ca_file), Path("/etc/ssl/cert.pem")):
        if bundle.is_file():
            cmd += ["--ro-bind", str(bundle.resolve()), ca_file]
            break

    for name in AGENT_FILES:
        cmd += ["--ro-bind", str(ROOT / name), "/agent/" + name]
    cmd += ["--ro-bind", str(ROOT / "assets/policy"), "/agent/assets/policy",
            "--chdir", "/agent", "--remount-ro", "/", "--", "/venv/bin/python", "-u"]
    return cmd


def start_agent(offline: bool) -> subprocess.Popen:
    env = {"PATH": "/usr/bin", "HOME": "/tmp", "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1",
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "ORT_DISABLE_TELEMETRY": "1"}
    if not offline:
        for name in ("OPENAI_API_KEY", "OPENAI_MODEL"):
            if name in os.environ:
                env[name] = os.environ[name]

    return subprocess.Popen(
        [*_sandbox_command(), "/agent/agent.py"], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        close_fds=True,
    )
