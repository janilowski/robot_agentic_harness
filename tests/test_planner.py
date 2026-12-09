import base64
import hashlib
import json
import unittest
from unittest.mock import Mock, call, patch

import httpx
from openai import OpenAI

import agent
from planner import INSTRUCTIONS, MAX_CALLS, MAX_IMAGES, MAX_INPUT_TOKENS, MAX_OUTPUT_TOKENS, run_mission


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

    @patch.dict("os.environ", {}, clear=True)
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
        self.assertEqual(image, {"type": "input_image", "detail": "high",
                                 "image_url": "data:image/jpeg;base64," + base64.b64encode(photo).decode()})
        next_turn = self.creates[2]["input"]
        self.assertIn("Looking for a clear path", next_turn[0]["content"])
        self.assertIn("Insufficient clearance", next_turn[-1]["output"][0]["text"])
        self.assertNotIn("base64", json.dumps(next_turn))
        for counted, generated in zip(self.counts, self.creates, strict=True):
            for key, value in counted.items():
                self.assertEqual(generated[key], value)
            self.assertEqual(generated["instructions"], INSTRUCTIONS)
            self.assertEqual(generated["model"], "gpt-6-luna")
            self.assertEqual(generated["max_output_tokens"], MAX_OUTPUT_TOKENS)
            self.assertEqual(generated["service_tier"], "default")
            self.assertFalse(generated["store"])
            self.assertFalse(generated["parallel_tool_calls"])

    def test_long_mission_keeps_actions_and_latest_sensor_readings(self):
        ranges = [1.23] * 12
        depth = [[1.0, 2.0, 3.0], [1.1, None, 2.1], [0.9, 0.87, 0.76]]
        scan = {"lidar_time_s": 1.1, "gyro_heading_change_deg": 8, "nearest_m_per_30deg_start_forward_then_left": ranges}
        pose = {"from_s": 0.98, "time_s": 2.18, "forward_m": 0.4, "left_m": 0.1,
                "contact_spread_m": 0.02, "unobserved_s": 0.0}
        camera = {"camera_time_s": 2.2, "gyro_heading_change_deg": 9, "odometry_since_start": pose,
                  "stereo_depth_m_top_to_bottom_left_to_right": depth, "valid_depth_fraction": 0.329}
        self.skill("scan", note="First decision.")
        self.skill("scan", note="Check again.")
        self.skill("observe", note="Looking for the folded robot.")
        self.skill("turn", degrees=40, note="Look left.")
        self.skill("scan", note="Check after turning.")
        self.skill("walk", speed_m_s=0.3, seconds=2, note="Try to move.")
        for _ in range(5):
            self.skill("stop", note="")
        self.skill("complete_mission", success=False, summary="Target unverified.")
        dispatch = Mock(side_effect=[
            {"ok": True, **scan, "lidar_time_s": 0.7},
            {"ok": True, **scan}, {"ok": True, **camera, "image_jpeg": b"first"},
            {"ok": True, "estimated_turn_deg": 37.5}, {"ok": False, "error": "No scan."},
            {"ok": False, "error": "Low clearance.", "drive_time_s": 0.4, "odometry_this_walk": pose},
            *[{"ok": True}] * 6,
        ])
        run_mission("Find the robot.", dispatch, self.client)
        final = self.creates[-1]["input"][0]["content"]
        self.assertIn("Find the robot.", final)
        self.assertIn("First decision.", final)
        memory = json.loads(final.splitlines()[-1])
        for tool, step, reading in (("scan", 2, scan), ("observe", 3, camera)):
            expected = {"step": step, **reading}
            expected["gyro_heading_since_start_deg"] = expected.pop("gyro_heading_change_deg")
            self.assertEqual(memory["latest_readings"][tool], expected)
        self.assertEqual(len(memory["actions"]), 11)
        self.assertEqual(memory["actions"][0]["note"], "First decision.")
        self.assertEqual(memory["actions"][3]["gyro_turn_this_action_deg"], 37.5)
        self.assertEqual(memory["actions"][5]["args"], {"speed_m_s": 0.3, "seconds": 2})
        self.assertEqual(memory["actions"][5]["drive_time_s"], 0.4)
        self.assertEqual(memory["actions"][5]["odometry_this_walk"], pose)
        self.assertEqual(memory["actions"][2]["odometry_since_start"], pose)
        self.assertFalse(memory["actions"][5]["ok"])
        self.assertIn("Low clearance.", memory["actions"][5]["error"])
        self.assertNotIn("base64", json.dumps(self.creates[-1]["input"]))

    def test_return_turn_has_distinct_command_and_mission_angles(self):
        self.skill("turn", degrees=-90, note="")
        self.skill("turn", degrees=90, note="")
        self.skill("scan", note="")
        self.skill("complete_mission", success=True, summary="Returned to initial heading.")
        dispatch = Mock(side_effect=[
            {"ok": True, "estimated_turn_deg": -87.9, "gyro_heading_change_deg": -87.9, "gyro_angle_time_s": 5.8},
            {"ok": True, "estimated_turn_deg": 87.6, "gyro_heading_change_deg": -0.2, "gyro_angle_time_s": 10.9},
            {"ok": True}, {"ok": True},
        ])
        record = Mock()
        run_mission("Turn right then left.", dispatch, self.client, record=record)
        feedback = json.loads(self.creates[2]["input"][-1]["output"][0]["text"])
        memory = json.loads(self.creates[3]["input"][0]["content"].splitlines()[-1])
        for result in (feedback, memory["actions"][1]):
            self.assertEqual(result["gyro_turn_this_action_deg"], 87.6)
            self.assertEqual(result["gyro_heading_since_start_deg"], -0.2)
            self.assertEqual(result["gyro_angle_time_s"], 10.9)
            self.assertNotIn("estimated_turn_deg", result)
            self.assertNotIn("gyro_heading_change_deg", result)
        self.assertEqual(record.call_args_list[1].args[2]["estimated_turn_deg"], 87.6)

    def test_worker_report_keeps_model_note_and_camera_digest(self):
        self.skill("observe", note="Checking the support.")
        self.skill("complete_mission", success=False, summary="Unknown support.")
        photo = b"exact camera bytes"
        with patch("agent.sys.stdin") as stdin, patch("agent.Skills") as skills, \
                patch("agent.exchange") as exchange, patch("planner.OpenAI", return_value=self.client):
            stdin.buffer.readline.return_value = b'{"offline":false,"mission":"Inspect."}'
            skills.return_value.observe.return_value = {"ok": True, "image_jpeg": photo}
            skills.return_value.complete_mission.return_value = {"ok": True}
            agent.main()
        report = exchange.call_args.args[1]
        self.assertIsNone(report["error"])
        action = report["actions"][0]
        self.assertEqual(action["note"], "Checking the support.")
        self.assertEqual(action["result"], {"ok": True, "image_sha256": hashlib.sha256(photo).hexdigest()})
        self.assertNotIn("image_sha256", json.dumps(self.creates[1]["input"]))

    def test_preflight_exhaustion_prevents_another_generation(self):
        self.count = MAX_INPUT_TOKENS
        self.skill("stop", note="")
        usage = {}
        with self.assertRaisesRegex(RuntimeError, "input-token budget"):
            run_mission("Stop, then observe.", Mock(return_value={"ok": True}), self.client, usage)
        self.assertEqual(usage, dict(input_tokens=MAX_INPUT_TOKENS, output_tokens=25, calls=1, count_calls=2))

    def test_extra_camera_read_is_text_only_in_feedback_and_report(self):
        for _ in range(MAX_IMAGES + 1):
            self.skill("observe", note="")
        self.skill("complete_mission", success=False, summary="Done.")
        dispatch = Mock(side_effect=[{"ok": True, "image_jpeg": b"jpeg"} for _ in range(MAX_IMAGES + 1)]
                                    + [{"ok": True}])
        record = Mock()
        run_mission("Look around.", dispatch, self.client, record=record)
        outputs = [request["input"][-1]["output"] for request in self.creates[1:]]
        self.assertEqual(sum(item["type"] == "input_image" for output in outputs for item in output), MAX_IMAGES)
        self.assertEqual(len(outputs[-1]), 1)
        last_read = record.call_args_list[MAX_IMAGES].args[2]
        self.assertIn("image_status", last_read)
        self.assertEqual(json.loads(outputs[-1][0]["text"])["image_status"], last_read["image_status"])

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
