import base64
import json
import unittest
from unittest.mock import Mock, call, patch

import httpx
from openai import OpenAI

from planner import MAX_CALLS, MAX_INPUT_TOKENS, MAX_OUTPUT_TOKENS, run_mission


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.creates = []
        self.counts = []
        self.outputs = []
        self.count = 900
        self.client = OpenAI(api_key="offline", http_client=httpx.Client(transport=httpx.MockTransport(self.respond)))
        self.addCleanup(self.client.close)

    def respond(self, request):
        body = json.loads(request.content)
        if request.url.path.endswith("/input_tokens"):
            self.counts.append(body)
            return httpx.Response(200, json={"object": "response.input_tokens", "input_tokens": self.count})
        self.assertTrue(request.url.path.endswith("/responses"))
        self.creates.append(body)
        return httpx.Response(200, json={
            "id": f"resp_{len(self.creates)}", "object": "response", "status": "completed",
            "output": self.outputs.pop(0),
            "usage": {"input_tokens": self.count, "output_tokens": 25, "total_tokens": self.count + 25},
        })

    def skill(self, name, **args):
        self.outputs.append([{
            "type": "function_call", "name": name, "arguments": json.dumps(args),
            "call_id": f"call_{len(self.outputs)}",
        }])

    @patch.dict("os.environ", {"OPENAI_MODEL": "gpt-6-luna"})
    def test_onboard_image_feedback_and_memory(self):
        self.skill("observe", note="Looking for a clear path.")
        self.outputs[0].insert(0, {"type": "reasoning", "id": "rs_test", "summary": [], "encrypted_content": "abc"})
        self.skill("walk", speed_m_s=0.3, seconds=2, note="Frame showed a path to the left.")
        self.skill("complete_mission", success=False, summary="Could not proceed.")
        photo = b"camera-bytes"
        dispatch = Mock(side_effect=[
            {"ok": True, "image_jpeg": photo, "valid_depth_fraction": 0.62},
            {"ok": False, "error": "Insufficient clearance."}, {"ok": True},
        ])
        usage = {}
        self.assertEqual(run_mission("Explore.", dispatch, self.client, usage), "Could not proceed.")
        self.assertEqual(dispatch.call_args_list, [
            call("observe", {}), call("walk", {"speed_m_s": 0.3, "seconds": 2}),
            call("complete_mission", {"success": False, "summary": "Could not proceed."}),
        ])
        self.assertEqual(usage, dict(input_tokens=2700, output_tokens=75, count_calls=3, calls=3))
        self.assertEqual(self.creates[1]["input"][1]["encrypted_content"], "abc")
        feedback = self.creates[1]["input"][-1]
        self.assertEqual(feedback["call_id"], "call_0")
        text, image = feedback["output"]
        self.assertEqual(json.loads(text["text"]), {"ok": True, "valid_depth_fraction": 0.62})
        self.assertEqual(image, {"type": "input_image", "detail": "low",
                                 "image_url": "data:image/jpeg;base64," + base64.b64encode(photo).decode()})
        next_turn = self.creates[2]["input"]
        self.assertIn("Looking for a clear path", next_turn[0]["content"])
        self.assertIn("Insufficient clearance", next_turn[-1]["output"][0]["text"])
        self.assertNotIn("base64", json.dumps(next_turn))
        for counted, generated in zip(self.counts, self.creates, strict=True):
            for key, value in counted.items():
                self.assertEqual(generated[key], value)
            self.assertEqual(generated["model"], "gpt-6-luna")
            self.assertEqual(generated["max_output_tokens"], MAX_OUTPUT_TOKENS)
            self.assertEqual(generated["service_tier"], "default")
            self.assertFalse(generated["store"])
            self.assertFalse(generated["parallel_tool_calls"])

    def test_preflight_exhaustion_prevents_another_generation(self):
        self.count = MAX_INPUT_TOKENS
        self.skill("stop", note="")
        usage = {}
        with self.assertRaisesRegex(RuntimeError, "input-token budget"):
            run_mission("Stop, then observe.", Mock(return_value={"ok": True}), self.client, usage)
        self.assertEqual(usage, dict(input_tokens=MAX_INPUT_TOKENS, output_tokens=25, calls=1, count_calls=2))

    def test_unknown_tools_and_unsafe_parameters_never_reach_dispatch(self):
        self.skill("teleport", x=1, y=1)
        self.skill("walk", speed_m_s=True, seconds=2, note="")
        self.skill("turn", degrees=121, note="")
        self.skill("walk", speed_m_s=0.3, seconds=0, note="")
        self.skill("scan", include_ground_truth=True, note="")
        self.skill("complete_mission", success=False, summary="Unable to proceed.")
        dispatch = Mock(return_value={"ok": True})
        run_mission("Explore.", dispatch, self.client)
        dispatch.assert_called_once_with("complete_mission", {"success": False, "summary": "Unable to proceed."})
        for request in self.creates[1:]:
            self.assertFalse(json.loads(request["input"][-1]["output"][0]["text"])["ok"])

    def test_last_turn_cannot_execute_another_action(self):
        for _ in range(MAX_CALLS):
            self.skill("scan", note="")
        dispatch = Mock(return_value={"ok": True})
        with self.assertRaisesRegex(RuntimeError, "decision budget"):
            run_mission("Keep scanning.", dispatch, self.client)
        self.assertEqual(dispatch.call_count, MAX_CALLS - 1)
        self.assertEqual(self.creates[-1]["tool_choice"], {"type": "function", "name": "complete_mission"})
