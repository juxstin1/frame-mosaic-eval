"""Offline checks of frozen request construction; no model calls."""
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]  # proposals/matched768_config/ -> repo root
CANDIDATE = os.environ.get("MATCHED_RUNNER_CANDIDATE")
if CANDIDATE:
    spec = importlib.util.spec_from_file_location("matched_candidate", CANDIDATE)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.ROOT = ROOT
    runner.CONFIG_PATH = ROOT / "runner/models.toml"
else:
    from runner import matched_768 as runner


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.config, self.source = runner.load_config(ROOT / "runner/models.toml")

    def test_prior_requests_preserved(self):
        fixtures = {
            "mistral": "deepinfra_matched768_schema_v1/mistral_sweep.jsonl",
            "scout": "deepinfra_matched768_schema_v1/scout_sweep.jsonl",
            "qwen30": "deepinfra_qwen30_matched768_schema_v1/qwen30_sweep.jsonl",
            "glmflash": "deepinfra_expansion_matched768_schema_v1/glmflash_sweep.jsonl",
            "gemma26": "deepinfra_expansion_matched768_schema_v1/gemma26_sweep.jsonl",
            "nemotron": "deepinfra_expansion_matched768_schema_v1/nemotron_sweep.jsonl",
            "qwen38": "deepinfra_expansion_matched768_schema_v1/qwen38_sweep.jsonl",
            "haiku55": "claude_matched768_haiku_object_v1/haiku55_sweep.jsonl",
            "sonnet55": "claude_matched768_sonnet_object_v1/sonnet55_sweep.jsonl",
        }
        for alias, path in fixtures.items():
            with self.subTest(alias=alias):
                old = json.loads((ROOT / "results" / path).read_text().splitlines()[0])
                plan = runner.resolve_plan(self.config, alias)
                for field in ["model", "response_format", "system_prompt", "max_tokens", "temperature"]:
                    self.assertEqual(plan[field], old[field], field)
                self.assertEqual(plan["request_options"], old.get("request_options", {}))
                body = runner.request_body(plan, b"image", old["prompt"])
                self.assertEqual(body["max_tokens"], old["max_tokens"])
                self.assertEqual(body.get("temperature"), old["temperature"])

    def test_deepinfra_high_matches_saved_round(self):
        manifest = json.loads((ROOT / "results/deepinfra_thinking4096_matched768_v1/protocol.json").read_text())
        for alias in ["glmflash", "gemma26", "nemotron", "qwen38"]:
            plan = runner.resolve_plan(self.config, alias, "thinking")
            self.assertEqual(plan["request_options"], manifest["request_options"][alias])
            self.assertEqual(plan["max_tokens"], manifest["output_cap"])
            self.assertEqual(plan["system_prompt"], manifest["system_prompt"])

    def test_opus_thinking_only_and_actual_request(self):
        with self.assertRaises(ValueError):
            runner.resolve_plan(self.config, "opus55", "direct")
        plan = runner.resolve_plan(self.config, "opus55", "thinking")
        body = runner.request_body(plan, b"image", "question")
        self.assertEqual(body["output_config"]["effort"], "high")
        self.assertEqual(body["output_config"]["format"]["schema"]["type"], "object")
        self.assertEqual(body["max_tokens"], 4096)
        self.assertEqual(body["system"], self.config["modes"]["thinking"]["system"])
        self.assertNotIn("temperature", body)
        self.assertEqual(plan["protocol"], "matched768_thinking4096_object_v1")

    def test_object_labels_and_format_override(self):
        for alias in ["haiku55", "sonnet55", "mistral"]:
            plan = runner.resolve_plan(self.config, alias, answer_format="object")
            self.assertEqual(plan["protocol"], "matched768_answer_object_v1")
            self.assertEqual(plan["answer_format"], "object")
        bare = runner.resolve_plan(self.config, "haiku55", answer_format="integer")
        self.assertEqual(bare["response_format"]["schema"], {"type": "integer"})

    def test_new_model_is_config_only(self):
        config = copy.deepcopy(self.config)
        config["models"]["new_example"] = {"id": "example/vision-model", "provider": "deepinfra", "direct": {}, "answer_format": "object"}
        plan = runner.resolve_plan(config, "new_example")
        self.assertEqual(plan["model"], "example/vision-model")
        self.assertEqual(plan["answer_format"], "object")

    def test_no_core_request_override(self):
        config = copy.deepcopy(self.config)
        config["models"]["mistral"]["direct"] = {"max_tokens": 999}
        with self.assertRaises(ValueError):
            runner.resolve_plan(config, "mistral")

    def test_mocked_call_logs_actual_object_settings(self):
        plan = runner.resolve_plan(self.config, "mistral", answer_format="object")
        response = {"model": plan["model"], "choices": [{"message": {"content": '{"answer":2}'}, "finish_reason": "stop"}]}
        captured = []
        def fake_urlopen(req, timeout):
            captured.append(json.loads(req.data))
            return io.BytesIO(json.dumps(response).encode())
        meta = {"condition": {"n": 4}, "image_wh": [[768, 768]]}
        digest = hashlib.sha256(self.source).hexdigest()
        with tempfile.TemporaryDirectory() as directory, patch.object(runner, "CASES", [("tile_probe", 4, False, 0)]), \
             patch.object(runner, "make_case", return_value=(b"image", {"probe_frame": 2}, meta, "question")), \
             patch.object(runner.urllib.request, "urlopen", side_effect=fake_urlopen):
            self.assertTrue(runner.run_model("mistral", "fake-test-key", Path(directory), "http://localhost", plan, digest))
            row = json.loads((Path(directory) / "mistral_sweep.jsonl").read_text())
        self.assertTrue(row["correct"])
        self.assertEqual(row["parsed"], 2)
        self.assertEqual(row["protocol"], "matched768_answer_object_v1")
        self.assertEqual(row["config_sha256"], digest)
        self.assertEqual(row["response_format"], captured[0]["response_format"])
        self.assertEqual(row["request_parameters"]["max_tokens"], captured[0]["max_tokens"])


if __name__ == "__main__":
    unittest.main()
