import json
import subprocess
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from demo import run_trial


class SupervisorTests(unittest.TestCase):
    def run_worker(self, code, exchange, timeout=1.5, trial=None):
        world = SimpleNamespace(exchange=exchange, ticks=0, data=SimpleNamespace(time=1.0), close=Mock(),
                                objects=[], trace=[[1.0, 0, 0, 0, 1]], camera_views=[])
        worker = subprocess.Popen([sys.executable, "-u", "-c", "import json,sys,time\n" + code],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        with patch("demo.World", return_value=world), patch("demo.start_agent", return_value=worker), \
                patch("demo.WALL_TIMEOUT_S", timeout):
            result = run_trial("Test the instrument link.", 42, offline=True, headless=True, trial=trial)
        self.assertIsNotNone(worker.poll())
        world.close.assert_called_once()
        return result

    def test_worker_failure_after_finish_invalidates_score(self):
        result = self.run_worker("""
sys.stdin.readline()
report = {'claim': {'success': True, 'summary': 'count=0'}, 'error': None, 'actions': [], 'usage': {}}
print(json.dumps({'channel': 'finish', 'argument': report}), flush=True)
assert json.loads(sys.stdin.readline()) == {'ok': True}
sys.exit(7)
""", Mock(), trial="survey")
        self.assertFalse(result["evaluation"]["success"])
        self.assertTrue(result["evaluation"]["claimed_success"])
        self.assertIn("run_error", result["evaluation"]["failure_reasons"])
        self.assertIn("7", result["error"])

    def test_partial_worker_message_cannot_block_past_deadline(self):
        started = time.monotonic()
        result = self.run_worker("""
sys.stdin.readline()
sys.stdout.write('{')
sys.stdout.flush()
time.sleep(1.5)
""", Mock(), timeout=0.2)
        self.assertIn("wall-clock budget", result["error"])
        self.assertIsNone(result["claim"])
        self.assertLess(time.monotonic() - started, 1.0)

    def test_blocked_sensor_reply_cannot_outlast_deadline(self):
        started = time.monotonic()
        exchange = Mock(return_value={"image": "A" * 64000})
        result = self.run_worker("""
sys.stdin.readline()
for _ in range(32):
    print(json.dumps({'channel':'stereo','argument':None}), flush=True)
time.sleep(1.5)
""", exchange, timeout=0.2)
        self.assertGreater(exchange.call_count, 0)
        self.assertLess(exchange.call_count, 32)
        self.assertIn("wall-clock budget", result["error"])
        self.assertLess(time.monotonic() - started, 1.0)

    def test_private_instrument_exception_stays_out_of_worker_reply(self):
        result = self.run_worker("""
sys.stdin.readline()
print(json.dumps({'channel':'scan','argument':None}), flush=True)
fault = json.loads(sys.stdin.readline())
assert 'fault' in fault
print(json.dumps({'channel':'finish','argument':{'error':None,'claim':None,'actions':[fault],'usage':{}}}), flush=True)
assert json.loads(sys.stdin.readline()) == {'ok':True}
""", Mock(side_effect=ValueError("private_target_535 /hidden/scene.xml")))
        self.assertIsNone(result["error"])
        self.assertNotIn("private_target_535", json.dumps(result))
        self.assertNotIn("scene.xml", json.dumps(result))

    def test_world_startup_failure_produces_a_trial_report(self):
        with patch("demo.World", side_effect=RuntimeError("Could not compile scene.")):
            result = run_trial("Inspect.", 99, offline=False, headless=True, trial="approach")
        self.assertEqual(result["seed"], 99)
        self.assertIn("Could not compile", result["error"])
        self.assertFalse(result["evaluation"]["success"])
        self.assertEqual(result["evaluation"]["failure_reasons"], ["run_error"])
        self.assertEqual(result["trial"], "approach")
        self.assertIn("started_at", result)
