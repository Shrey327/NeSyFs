import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx2 as httpx

import showcase
from nesyfs.catalog import HF_CARDS, matched_results
from nesyfs.config import Settings, provider_options
from nesyfs.evaluation import METHODS
from nesyfs.knowledge_graph import MemoryKnowledgeGraph
from nesyfs.llm import NeSyFSLanguageModel
from nesyfs.models import MemoryDelta


ENV = {"HF_TOKEN": "fake-hf-token", "OPENAI_API_KEY": "other-key", "NESYFS_GRAPH": "memory"}


class CatalogTests(unittest.TestCase):
    def test_secrets_stay_server_side_and_credentials_are_independent(self):
        with patch.dict(os.environ, ENV, clear=True), patch("nesyfs.config.build_opener"):
            options = provider_options()
            self.assertNotIn(ENV["HF_TOKEN"], json.dumps(options))
            self.assertNotIn(ENV["OPENAI_API_KEY"], json.dumps(options))
            self.assertEqual({o["id"] for o in options if o["runtime"] == "Hugging Face" and o["ready"]},
                             set(HF_CARDS))
            self.assertEqual(Settings.from_env("openai").hf_token, "")
            for provider, card in HF_CARDS.items():
                settings = Settings.from_env(provider)
                self.assertEqual(settings.model, card.repo)
                self.assertEqual(settings.openai_api_key, "")
                self.assertNotIn(settings.hf_token, repr(settings))
            del os.environ["HF_TOKEN"]
            with self.assertRaisesRegex(ValueError, "HF_TOKEN"):
                Settings.from_env("hf_qwen4_35b")
            self.assertFalse(any(o["ready"] for o in provider_options() if o["id"] in HF_CARDS))

    def test_hf_requests_through_actual_sdk_without_network_or_memo(self):
        requests = []

        def send(client, request, **kwargs):
            requests.append(request)
            response = {"id": "chatcmpl-test", "object": "chat.completion", "created": 1,
                        "model": json.loads(request.content)["model"],
                        "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant", "content": '{"action":"open fridge"}',
                                                 "reasoning_content": "private"}}],
                        "usage": {"prompt_tokens": 15, "completion_tokens": 5, "total_tokens": 20}}
            return httpx.Response(200, json=response, request=request)

        with patch.dict(os.environ, ENV, clear=True), patch.object(httpx.Client, "send", send):
            for provider, card in HF_CARDS.items():
                settings = Settings.from_env(provider)
                events = []
                model = NeSyFSLanguageModel(settings.model, settings.api_key, provider, on_call=events.append)
                for _ in range(2):
                    self.assertEqual(model.propose_action("store", "apple", []).action, "open fridge")
                self.assertEqual(events[-1]["completion_tokens"], 5)
                self.assertNotIn("private", json.dumps(events))
                self.assertNotIn(ENV["HF_TOKEN"], json.dumps(events))
                request = requests[-1]
                self.assertEqual(str(request.url), "https://router.huggingface.co/v1/chat/completions")
                self.assertEqual(request.headers["authorization"], "Bearer fake-hf-token")
                body = json.loads(request.content)
                self.assertEqual(body["model"], card.repo)
                self.assertEqual(body.get("reasoning_effort"), card.effort)
                self.assertEqual(body["max_tokens"], 4096 if card.effort == "low" else 768)
            self.assertEqual(len(requests), 2 * len(HF_CARDS))
            with self.assertRaises(ValueError):
                NeSyFSLanguageModel("some/other-model", "secret", "hf_qwen4_35b")

    def test_graph_refreshes_triples_and_isolates_sessions(self):
        graph = MemoryKnowledgeGraph()
        delta = MemoryDelta(facts=[{"subject": "apple", "predicate": "on", "object": "table"}])
        for session in ("one", "two"):
            graph.upsert(session, delta, "first")
        fact = graph.retrieve("one", ["table"])[0]
        graph.upsert("one", delta, "next")
        self.assertEqual([f.id for f in graph.retrieve("one", ["apple"])], [fact.id])
        graph.upsert("one", MemoryDelta(superseded_fact_ids=[fact.id]), "gone")
        self.assertFalse(graph.retrieve("one", ["apple"]))
        self.assertTrue(graph.retrieve("two", ["apple"]))

    def test_scripted_walkthrough_uses_the_planner_without_external_services(self):
        app = showcase.Showcase()
        with patch.dict(os.environ, {}, clear=True), patch("showcase.NeSyFSLanguageModel") as model, \
                patch("showcase.Neo4jKnowledgeGraph") as graph:
            sid = app.start(showcase.TASK, "demo")["session_id"]
            steps = [app.step(sid) for _ in range(3)]
            model.assert_not_called()
            graph.assert_not_called()
        self.assertTrue(steps[-1]["completed"])
        self.assertEqual([step["action"] for step in steps], ["take apple", "open fridge", "put apple in fridge"])
        self.assertTrue(any(e["stage"] == "planning" for e in steps[1]["events"]))

    def test_matched_aggregates_exclude_incomplete_and_keep_errors_visible(self):
        episodes = [{"task_id": "apple", "repeat": repeat, "method": method, "status": "completed",
                     "success": True, "tokens": {"total": 20}} for method in METHODS for repeat in [1, 2]]
        episodes[0].update(status="error", error="ValidationError")
        episodes[3]["tokens"] = None
        run = dict(model="a", provider="openai", status="completed_with_errors", run_id="new", repeats=2,
                   methods=list(METHODS), task_ids=["apple"], cache_enabled=False, settings={"reflection_limit": 1},
                   action_budget=6, source_sha256={"evaluation.py": "a"}, episodes=episodes)
        runs = [run, dict(run, run_id="older"), dict(run, model="b", run_id="second"),
                dict(run, action_budget=5), dict(run, source_sha256={"evaluation.py": "b"}),
                dict(run, graph_backend="memory"), dict(run, status="cancelled"),
                dict(run, cache_enabled=True), dict(run, episodes=episodes[1:])]
        groups = matched_results(runs, METHODS)
        self.assertEqual([len(g) for g in groups], [2, 1, 1, 1])
        self.assertEqual(groups[0][0]["run_id"], "new")
        metrics = groups[0][0]["metrics"]
        self.assertEqual(metrics["reactive"]["wins"], 1)
        self.assertEqual(metrics["reactive"]["count"], 1)
        self.assertEqual(metrics["reactive"]["errors"], 1)
        self.assertIsNone(metrics["history"]["tokens"])


class InlineThread:
    def __init__(self, target, **kwargs):
        self.start = target


class BatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.lab = showcase.EvaluationManager(Path(tmp.name))
        self.payload = {"task_ids": ["apple_table_fridge"], "repeats": 1, "max_steps": 3,
                        "providers": ["hf_qwen4_35b", "hf_deepseek_flash"]}

    @patch.dict(os.environ, ENV, clear=True)
    @patch("nesyfs.config.build_opener")
    @patch("showcase.threading.Thread", InlineThread)
    def test_batch_progress_and_cancellation(self, opener):
        paths = []
        def compare(**kwargs):
            paths.append(kwargs["output_path"])
            kwargs["on_episode"]({"episodes": [{}] * 6})
            return {"status": "completed"}

        with patch("nesyfs.evaluation.run_comparison", side_effect=compare) as runner:
            result = self.lab.start(self.payload)
            self.assertEqual(result["completed"], 12)
            self.assertEqual(result["total"], 12)
            self.assertEqual(len(set(paths)), 2)
            self.assertEqual([call.kwargs["settings"].provider for call in runner.call_args_list],
                             self.payload["providers"])
            self.assertNotIn(ENV["HF_TOKEN"], json.dumps(result))
        with patch("nesyfs.evaluation.run_comparison", side_effect=lambda **kw: self.lab.cancel()) as runner:
            result = self.lab.start(self.payload)
            self.assertEqual(runner.call_count, 1)
            self.assertTrue(result["warning"])

    @patch.dict(os.environ, ENV, clear=True)
    @patch("nesyfs.config.build_opener")
    def test_validates_entire_queue_before_start(self, opener):
        for invalid in ([], ["demo"], ["openai", "openai"], ["openai", "untrusted"],
                        ["openai", *list(HF_CARDS)[:3]], [None], "openai"):
            with self.assertRaises(showcase.UserError):
                self.lab.start(dict(self.payload, providers=invalid))

    @patch.dict(os.environ, ENV, clear=True)
    @patch("nesyfs.config.build_opener")
    @patch("showcase.threading.Thread", InlineThread)
    def test_real_runner_hf_batch_records_separate_results_without_secrets(self, opener):
        def send(client, request, **kwargs):
            body = json.loads(request.content)
            schema = json.loads(body["messages"][0]["content"].split("Schema: ")[1])
            value = {"ActionProposal": {"action": "take apple"}, "Reflection": {"aligned": True},
                     "EntityNames": {"names": ["apple"]}, "MemoryDelta": {}}[schema["title"]]
            return httpx.Response(200, json={
                "id": "test", "object": "chat.completion", "created": 1, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": json.dumps(value)}}],
                "usage": {"prompt_tokens": 6, "completion_tokens": 4, "total_tokens": 10}
            }, request=request)

        with patch.object(httpx.Client, "send", send):
            result = self.lab.start(dict(self.payload, max_steps=1))
        self.assertIsNone(result["error"])
        self.assertEqual(result["completed"], 12)
        runs = self.lab.history()["runs"]
        self.assertNotIn(ENV["HF_TOKEN"], json.dumps(runs))
        self.assertNotIn(ENV["OPENAI_API_KEY"], json.dumps(runs))
        groups = matched_results(runs, METHODS)
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0]), 2)
        self.assertEqual(groups[0][0]["metrics"]["reactive"]["tokens"], 10)

    @patch.dict(os.environ, ENV, clear=True)
    @patch("nesyfs.config.build_opener")
    @patch("showcase.threading.Thread", InlineThread)
    def test_auth_failure_stops_before_next_architecture_or_model(self, opener):
        def deny(request, **kwargs):
            return httpx.Response(401, json={"error": {"message": "sensitive error text"}}, request=request)
        with patch.object(httpx.Client, "send", side_effect=deny) as transport:
            result = self.lab.start(self.payload)
        self.assertTrue(result["error"])
        self.assertEqual(transport.call_count, 1)
        self.assertNotIn("sensitive error text", json.dumps(self.lab.history()))
