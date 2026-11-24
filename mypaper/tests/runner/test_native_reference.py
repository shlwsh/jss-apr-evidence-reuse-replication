"""原生参照的日志脱敏和工具协议回归（不调用服务）。"""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.diag_native_reference import scrub
from experiments.runner.native_session_log import NativeSessionLog
from experiments.runner.native_session_summary import summarize_session


class RedactionTests(unittest.TestCase):
    def test_nested_secret_and_path_are_serializable(self):
        data = {"messages": [{"content": "prefix actual-secret suffix"}],
                "api_key": "not-the-same", "output": Path("trace.json")}
        result = json.dumps(scrub(data, "actual-secret"))
        self.assertNotIn("actual-secret", result)
        self.assertNotIn("not-the-same", result)
        self.assertIn("trace.json", result)

    def test_append_log_redacts_before_write_and_has_contiguous_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            p = directory / "session_events.jsonl"
            log = NativeSessionLog(p, "session-one", "sensitive-value")
            log.append("model_request", {"call_id": "m1", "messages": [{"content": "sensitive-value"}]})
            log.append("model_response", {"call_id": "m1", "response": {"usage": {"prompt_tokens": 12, "completion_tokens": 3}}})
            (directory / "result.json").write_text(json.dumps({"status": "blocked", "evaluation": {"status": "not_started"}}))
            self.assertNotIn("sensitive-value", p.read_text())
            rows = [json.loads(line) for line in p.read_text().splitlines()]
            self.assertEqual([r["seq"] for r in rows], [0, 1])
            self.assertEqual(len({r["event_id"] for r in rows}), 2)
            summary = summarize_session(directory)
            self.assertTrue(summary["event_sequence_valid"])
            self.assertEqual(summary["input_tokens"], 12)
            self.assertEqual(summary["output_tokens"], 3)
            with self.assertRaises(ValueError):
                NativeSessionLog(p, "session-one", "secret")


@unittest.skipUnless(importlib.util.find_spec("minisweagent"), "native framework optional")
class NativeProtocolTests(unittest.TestCase):
    def test_native_model_keeps_tool_call_and_tool_result_identity(self):
        os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
        os.environ["MSWEA_SILENT_STARTUP"] = "1"
        os.environ["MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT"] = "1"
        from litellm import ModelResponse
        from minisweagent.models.litellm_model import LitellmModel
        from minisweagent.models.utils.actions_toolcall import BASH_TOOL
        response = ModelResponse(model="test-model", choices=[{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": "inspect", "tool_calls": [{"id": "tc-native-1",
            "type": "function", "function": {"name": "bash", "arguments": '{"command":"pwd"}'}}]}}],
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
        model = LitellmModel(model_name="openai/test-model")
        with patch("litellm.completion", return_value=response) as completion, patch.object(model, "_calculate_cost", return_value={"cost": .01}):
            message = model.query([{"role": "user", "content": "inspect"}])
        self.assertEqual(completion.call_args.kwargs["tools"], [BASH_TOOL])
        self.assertNotIn("response_format", completion.call_args.kwargs)
        self.assertEqual(message["extra"]["actions"][0]["command"], "pwd")
        observed = model.format_observation_messages(message, [{"output": "/testbed", "returncode": 0,
                                                               "exception_info": ""}])
        self.assertEqual(observed[0]["role"], "tool")
        self.assertEqual(observed[0]["tool_call_id"], "tc-native-1")


if __name__ == "__main__":
    unittest.main()
