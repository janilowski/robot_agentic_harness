import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from isolation import AGENT_FILES, ROOT, start_agent


class IsolationTests(unittest.TestCase):
    def probe(self, offline, code):
        # Replace the worker entrypoint for this test only. Run its actual sandbox,
        # mounts, file descriptors, credential filter and interpreter unchanged.
        popen = subprocess.Popen

        def run_probe(argv, **kwargs):
            self.assertEqual(os.path.basename(argv[-1]), "agent.py")
            self.assertNotIn("test-only-key", argv)
            return popen([*argv[:-1], "-c", code], **kwargs)

        with patch("isolation.subprocess.Popen", side_effect=run_probe):
            with start_agent(offline) as process:
                out, _ = process.communicate(timeout=10)
        self.assertEqual(process.returncode, 0)
        return json.loads(out)

    def test_worker_cannot_read_private_scene_host_tmp_or_parent(self):
        with tempfile.NamedTemporaryFile() as private:
            os.set_inheritable(private.fileno(), True)
            paths = [str(ROOT / ".env"), str(ROOT / "scene.xml"), private.name, str(ROOT / "evaluation.py"),
                     str(ROOT / "assets/go2/go2.xml"), "evaluation.py", "assets/go2/go2.xml",
                     "/run/user", "/sys", "/proc/1/root" + private.name]
            code = f"""
import importlib.util, json, os, ssl, sys, tempfile
import numpy, onnxruntime, openai
from locomotion import Locomotion
Locomotion()
# The worker may write temporary data without accessing the host's files.
with tempfile.TemporaryFile() as temp:
    temp.write(b'worker')
try:
    inherited_fd = os.fstat({private.fileno()}).st_ino == {os.fstat(private.fileno()).st_ino}
except OSError:
    inherited_fd = False
try:
    with open({private.name!r}, 'r+b'):
        host_write = True
except OSError:
    host_write = False
print(json.dumps({{
    'files': sorted(os.listdir('.')),
    'leaks': [path for path in {paths!r} if os.path.exists(path)],
    'host_write': host_write,
    'modules': [m for m in ['evaluation', 'rig', 'world', 'demo', 'mujoco']
                if importlib.util.find_spec(m) is not None],
    'inherited_private_fd': inherited_fd,
    'pid_namespace': os.readlink('/proc/self/ns/pid') if sys.platform == 'linux' else None,
    'home': os.environ['HOME'], 'keys': sorted(os.environ),
    'ca_bundle': bool(ssl.create_default_context().cert_store_stats()['x509_ca']),
}}))
"""
            with patch.dict(os.environ, {"OPENAI_API_KEY": "test-only-key", "SCORE": "private",
                                         "PYTHONPATH": str(ROOT), "DISPLAY": ":1"}):
                result = self.probe(True, code)

        self.assertEqual(result["files"], sorted([*AGENT_FILES, "assets"]))
        self.assertEqual(result["leaks"], [])
        self.assertEqual(result["modules"], [])
        self.assertFalse(result["inherited_private_fd"])
        self.assertFalse(result["host_write"])
        if sys.platform == "linux":
            self.assertNotEqual(result["pid_namespace"], os.readlink("/proc/self/ns/pid"))
            self.assertEqual(result["home"], "/tmp")
        self.assertTrue(result["ca_bundle"])
        self.assertFalse({"OPENAI_API_KEY", "PYTHONPATH", "SCORE", "DISPLAY"} & set(result["keys"]))

    def test_only_live_worker_gets_the_selected_key_and_model(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-only-key", "OPENAI_MODEL": "gpt-6-luna",
                                     "OPENAI_BASE_URL": "http://localhost", "SCENE_SEED": "42"}):
            result = self.probe(False, """
import json, os
print(json.dumps([os.environ['OPENAI_API_KEY']=='test-only-key', os.environ['OPENAI_MODEL'],
                  'OPENAI_BASE_URL' in os.environ, 'SCENE_SEED' in os.environ]))
""")
        self.assertEqual(result, [True, "gpt-6-luna", False, False])
