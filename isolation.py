"""Start the sensor-only worker inside its operating system sandbox."""

from contextlib import contextmanager, ExitStack
import os
from pathlib import Path
import shutil
import ssl
import subprocess
import sys
import sysconfig
import tempfile

ROOT = Path(__file__).resolve().parent
AGENT_FILES = ("agent.py", "skills.py", "planner.py", "locomotion.py", "odometry.py")


def _linux_command(venv):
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


def _macos_command(venv, worker, scratch, offline):
    venv = venv.resolve()
    base = Path(sys.base_prefix).resolve()
    packages = Path(sysconfig.get_path("purelib")).resolve()
    params = {
        "PYTHON": Path(sys.executable).resolve(), "BASE": base, "BASE_PARENT": base.parent, "VENV": venv,
        "BASE_PACKAGES": base / packages.relative_to(venv), "MUJOCO": packages / "mujoco",
        "CAFILE": ssl.get_default_verify_paths().openssl_cafile, "WORKER": worker, "SCRATCH": scratch,
        "NETWORK": "offline" if offline else "live",
    }
    cmd = ["/usr/bin/sandbox-exec"]
    for key, value in params.items():
        cmd.extend(["-D", f"{key}={value}"])
    cmd.extend(["-f", str(ROOT / "macos-agent.sb"), sys.executable, "-su", str(worker / "agent.py")])
    return cmd


@contextmanager
def start_agent(offline: bool):
    venv = Path(sys.prefix)
    if venv == Path(sys.base_prefix):
        raise RuntimeError("Run the demo in its locked uv virtual environment.")

    env = {"PATH": "/usr/bin", "HOME": "/tmp", "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1",
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "ORT_DISABLE_TELEMETRY": "1"}
    if not offline:
        for name in ("OPENAI_API_KEY", "OPENAI_MODEL"):
            if name in os.environ:
                env[name] = os.environ[name]

    with ExitStack() as stack:
        cwd = None
        if sys.platform == "darwin":
            # Seatbelt controls file access in place. Stage the public files in their own directory.
            root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="go2-"))).resolve()
            cwd, scratch = root / "agent", root / "tmp"
            cwd.mkdir()
            scratch.mkdir()
            for name in AGENT_FILES:
                shutil.copyfile(ROOT / name, cwd / name)
            shutil.copytree(ROOT / "assets/policy", cwd / "assets/policy")
            env.update(HOME=str(scratch), TMPDIR=str(scratch))
            cmd = _macos_command(venv, cwd, scratch, offline)
        else:
            cmd = [*_linux_command(venv), "/agent/agent.py"]
        with subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              close_fds=True) as worker:
            yield worker
