import asyncio
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx

from backend.processing.gemini_quota import SharedGeminiQuota
from backend.processing.gemini_video import ExperimentError, GeminiVideoAnalyzer, VideoSettings
from backend.search import flash_lite_reranker as flash
from backend.search.gemma_reranker import cache_key as gemma_key
from scripts.embedding_experiment import write_json
from scripts.reranking_experiment import evaluate_run, _failure_adjusted


class APIError(Exception):
    def __init__(self, status, details=None):
        self.code = status
        self.details = details


class Clock:
    def __init__(self):
        self.now = 0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def response(scores):
    return SimpleNamespace(
        output_text=json.dumps({"scores": scores}),
        usage=SimpleNamespace(total_input_tokens=100, total_output_tokens=20,
                              total_thought_tokens=3, total_cached_tokens=0, total_tokens=123),
        model_version=flash.MODEL,
    )


class FlashTests(unittest.TestCase):
    def setUp(self):
        self.runner = asyncio.Runner()
        self.addCleanup(self.runner.close)
        self.clock = Clock()
        self.quota = Mock()
        self.api = AsyncMock(return_value=response([3, 0]))
        self.client = SimpleNamespace(aio=SimpleNamespace(
            interactions=SimpleNamespace(create=self.api),
            models=SimpleNamespace(generate_content=AsyncMock()),
        ))

    def engine(self, **kw):
        return flash.FlashLiteReranker(
            self.client, self.runner, self.quota, max_requests=12, rpm=15,
            clock=self.clock, sleep=self.clock.sleep, **kw,
        )

    def assess(self, ids=("a", "b"), engine=None):
        self.attempts = []
        self.timing = {"quota_wait_seconds": 0.0, "retry_backoff_seconds": 0.0}
        return (engine or self.engine()).assess("{}", ids, self.attempts, self.timing)

    def test_native_schema_model_and_telemetry(self):
        self.assertEqual(self.assess(), {"scores": [3, 0]})
        sent = self.api.call_args.kwargs
        self.assertEqual(sent["model"], "gemini-3.5-flash-lite")
        self.assertEqual(sent["input"], "{}")
        self.assertEqual(sent["system_instruction"], flash.PROMPT)
        self.assertEqual(sent["generation_config"], {"thinking_level": "minimal", "max_output_tokens": 128})
        self.assertIs(sent["store"], False)
        self.assertEqual(sent["response_format"]["type"], "text")
        self.assertEqual(sent["response_format"]["mime_type"], "application/json")
        schema = sent["response_format"]["schema"]
        self.assertEqual(schema["properties"]["scores"]["minItems"], 2)
        self.assertEqual(schema["properties"]["scores"]["maxItems"], 2)
        self.assertFalse(schema["additionalProperties"])
        self.client.aio.models.generate_content.assert_not_awaited()
        self.assertEqual(self.attempts[0]["input_tokens"], 100)
        self.assertEqual(self.attempts[0]["cost"]["usd"], .0000875)

    def test_context_deduplicates_whole_strings_and_keeps_details(self):
        payload, ids = flash.prompt_input("Чай", [{
            "id": "secret", "_score": .61, "user_id": 7,
            "analysis": {"title": "Сенча", "category": "", "search_text": "Чай с яблоками и корицей",
                         "tags": [" ", "Сенча", "рецепт", "рецепт"], "key_details": ["Тёплый напиток", "Чай с яблоками и корицей"],
                         "transcript": "private", "embedding": [1], "summary": "Чай с яблоками и корицей",
                         "mentioned_items": ["коричное яблоко", "app:/users/7/private_content/a.json"]},
        }])
        self.assertEqual(ids, ["secret"])
        candidate, = json.loads(payload)["candidates"]
        self.assertEqual(candidate["summary"], "Чай с яблоками и корицей")
        self.assertNotIn("search_text", candidate)
        self.assertNotIn("category", candidate)
        self.assertEqual(candidate["tags"], ["рецепт"])
        self.assertEqual(candidate["key_details"], ["Тёплый напиток"])
        for excluded in ("private", "embedding", "0.61", "user_id", "secret"):
            self.assertNotIn(excluded, payload)

    def test_cache_key_includes_order_and_not_gemma_namespace(self):
        docs = [{"id": "x", "analysis": {"title": "X"}}, {"id": "y", "analysis": {"title": "Y"}}]
        a, _ = flash.prompt_input("X", docs)
        b, _ = flash.prompt_input("X", docs[::-1])
        self.assertNotEqual(flash.cache_key(a), flash.cache_key(b))
        self.assertNotEqual(flash.cache_key(a), gemma_key(a))

    def test_interactions_cache_uses_new_config_version(self):
        payload, _ = flash.prompt_input("X", [{"id": "x", "analysis": {"title": "X"}}])
        config = flash.generation_config(1, "interactions")
        prior = json.dumps(
            [flash.MODEL, flash.PROMPT_VERSION, "interactions", config, payload],
            ensure_ascii=False, sort_keys=True,
        )
        self.assertNotEqual(flash.cache_key(payload), hashlib.sha256(prior.encode()).hexdigest())
        self.assertEqual(flash.cache_key(payload), flash.cache_key(payload, "interactions"))

    def test_validates_length_integers_bounds_fields_and_duplicate_keys(self):
        for bad in ('{"scores":[1]}', '{"scores":[1,4]}', '{"scores":[-1,2]}', '{"scores":[true,1]}',
                    '{"scores":[1.0,1]}', '{"scores":[1,1],"extra":1}', '{"scores":[1,0],"scores":[0,1]}', 'no'):
            with self.subTest(bad=bad), self.assertRaisesRegex(ExperimentError, "invalid_flash_reply"):
                flash.parse_reply(bad, ["a", "b"])

    def test_no_candidates_skips_api_and_all_zero_is_empty(self):
        self.assertEqual(self.assess(()), {"scores": []})
        self.api.assert_not_awaited()
        self.quota.reserve.assert_not_called()
        self.assertEqual(flash.selected_results({"scores": [0, 0]}, ["a", "b"], 1), [])

    def test_stable_sorting_and_max_results(self):
        scores = {"scores": [1, 3, 0, 2, 2, 3, 1]}
        ids = list("abcdefg")
        self.assertEqual(flash.selected_results(scores, ids, 1), list("bfdea"))
        self.assertEqual(flash.selected_results(scores, ids, 2), list("bfde"))

    def test_503_504_timeout_and_invalid_each_allow_one_retry(self):
        for failure, reason in ((APIError(503), "unavailable"), (APIError(504), "gateway_timeout"),
                                (TimeoutError(), "timeout"), (response([3]), "invalid_flash_reply")):
            with self.subTest(reason=reason):
                self.api.reset_mock()
                self.api.side_effect = [failure, response([3, 0])]
                self.assertEqual(self.assess()["scores"], [3, 0])
                self.assertEqual(self.api.await_count, 2)
                self.assertTrue(self.attempts[1]["retry"])
                self.assertEqual(self.attempts[0]["error"]["reason"], reason)

    def test_timeout_retry_gets_fresh_config_and_remaining_sdk_timeout(self):
        seen_additional_properties = []

        async def times_out(**request):
            self.clock.now += 7
            schema = request["response_format"]["schema"]
            seen_additional_properties.append(schema["additionalProperties"])
            schema["additionalProperties"] = True
            raise TimeoutError

        self.api.side_effect = times_out
        engine = self.engine()
        with self.assertRaisesRegex(ExperimentError, "deadline_exceeded"):
            self.assess(engine=engine)
        first, retry = (call.kwargs for call in self.api.await_args_list)
        self.assertEqual(first["timeout"], 7)
        self.assertEqual(retry["timeout"], 4.5)
        self.assertIsNot(first["response_format"], retry["response_format"])
        self.assertEqual(seen_additional_properties, [False, False])
        self.assertEqual(first["input"], retry["input"])

    def test_429_without_retry_hint_pauses_the_shared_model(self):
        self.api.side_effect = APIError(429)
        with self.assertRaisesRegex(ExperimentError, "quota_or_rate_limit"):
            self.assess()
        self.quota.pause.assert_called_once_with(flash.MODEL, 60)
        self.api.assert_awaited_once()

    def test_shared_budget_includes_video_reservations_and_bounded_wait(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"ALIVE_FLASH_LITE_RPM": "1"}):
            path = Path(directory) / "quota.sqlite3"
            quota = SharedGeminiQuota(path, clock=lambda: 1_800_000_000 + self.clock())
            video = GeminiVideoAnalyzer(Mock(), shared_quota=quota)
            video._reserve_generation(VideoSettings(flash.MODEL), 10)
            self.quota = SharedGeminiQuota(path, clock=lambda: 1_800_000_000 + self.clock(), busy_timeout=.1)
            with self.assertRaisesRegex(ExperimentError, "deadline_exceeded"):
                self.assess(engine=self.engine(deadline=1))
            self.api.assert_not_awaited()
            self.assertEqual(self.timing["quota_wait_seconds"], .75)

    def test_hard_api_deadline_cancels_pending_call(self):
        cancelled = []

        async def stalled(**_):
            try:
                await asyncio.sleep(10)
            finally:
                cancelled.append(True)

        self.api.side_effect = stalled
        engine = flash.FlashLiteReranker(
            self.client, self.runner, self.quota, max_requests=2, rpm=15,
            deadline=.02, attempt_timeout=.05,
        )
        with self.assertRaisesRegex(ExperimentError, "deadline_exceeded"):
            self.assess(engine=engine)
        self.assertEqual(cancelled, [True])
        self.api.assert_awaited_once()

    def test_failed_negative_is_not_correctly_rejected(self):
        rows = [{"relevance": {}, "strategies": {"R4": None}},
                {"relevance": {}, "strategies": {"R4": []}}]
        metrics = _failure_adjusted(rows, "R4")
        self.assertEqual(metrics["correct_negative_rejection"], .5)
        self.assertFalse(metrics["complete"])
        self.assertEqual(metrics["failed_queries"], 1)

    def test_experiment_uses_same_reply_and_compares_only_intersection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, history = root / "D", root / "gemma"
            judgments = [{"id": "q1", "query": "суп", "relevance": {"a": 3}},
                         {"id": "q2", "query": "пусто", "relevance": {}}]
            candidates = [{"id": "a", "score": .8}, {"id": "b", "score": .6}]
            write_json(source / "corpus.json", {"documents": [{"id": "a", "analysis": {"title": "Суп"}},
                                                             {"id": "b", "analysis": {"title": "Книга"}}]})
            write_json(source / "judgments.json", judgments)
            write_json(source / "summary.json", {"completed": [{"configuration": "D"}], "error": None})
            write_json(source / "D.json", {"configuration": "D", "enriched": True, "model": "gemini-embedding-2",
                                          "dimension": 768, "queries": [{**q, "ranking": candidates} for q in judgments]})
            write_json(history / "summary.json", {"source": str(source), "model": "gemma-4-31b-it", "usage": {}})
            write_json(history / "rankings.json", [
                {**judgments[0], "original_candidates": candidates, "strategies": {"R2": ["a"], "R3": ["a"]},
                 "gemma_candidate_ids": {"candidate_01": "a", "candidate_02": "b"},
                 "gemma_assessments": [{"id": "candidate_01", "relevance": 3, "reason": "Да"},
                                       {"id": "candidate_02", "relevance": 0, "reason": "Нет"}]},
                {**judgments[1], "original_candidates": candidates, "strategies": {"R2": None, "R3": None}},
            ])
            self.api.side_effect = [response([3, 1]), response([0, 0])]
            report = evaluate_run(source, root / "run", root / "cache", self.engine(),
                                  provider="flash-lite", gemma_source=history)
            cached = evaluate_run(source, root / "cached", root / "cache", use_cache=True,
                                  provider="flash-lite", gemma_source=history)
            self.assertEqual(self.api.await_count, 2)
            self.assertEqual(report["common_success_subset"]["ids"], ["q1"])
            self.assertEqual(report["metrics"]["R4"]["irrelevant_returned"], 1)
            self.assertEqual(report["metrics"]["R5"]["irrelevant_returned"], 0)
            self.assertEqual(report["metrics"]["R5"]["correct_negative_rejection"], 1)
            self.assertEqual(report["flash_profile"], "interactions")
            self.assertEqual(report["cache_config_version"], flash.CACHE_CONFIG_VERSION)
            self.assertEqual(cached["usage"]["api_calls"], 0)

    def test_google_400_saves_only_classified_message_and_known_fields(self):
        secret = "AIza-fake-secret https://private.test/fixture Book not for logs"
        self.api.side_effect = APIError(400, {
            "error": {"status": "INVALID_ARGUMENT", "message": f"Unknown field responseJsonSchema. {secret}",
                      "details": [{"@type": "type.googleapis.com/google.rpc.BadRequest",
                                   "fieldViolations": [{"field": "generationConfig.responseJsonSchema.properties.scores.minItems",
                                                        "description": f"minItems is not supported. {secret}"}]}]},
        })
        with self.assertRaises(ExperimentError):
            self.assess()
        diagnostic = self.attempts[0]["google_diagnostic"]
        self.assertEqual(diagnostic["google_status"], "INVALID_ARGUMENT")
        self.assertIn("minItems", diagnostic["fields"])
        self.assertIn("response_json_schema", diagnostic["fields"])
        self.assertIn("не поддерживает", diagnostic["description"])
        self.assertIn("Unknown field responseJsonSchema", diagnostic["google_message"])
        for value in ("private.test", "AIza", "Book"):
            self.assertNotIn(value, json.dumps(self.attempts, ensure_ascii=False))
        self.api.assert_awaited_once()

    def test_real_sdk_interactions_reads_body_and_does_not_retry_503(self):
        from scripts.diagnose_flash_lite import probe

        payload, ids = flash.prompt_input("PRIVATE QUERY", [{"id": "id", "analysis": {"title": "PRIVATE TITLE"}}])
        responses = {
            400: {"status": "INVALID_ARGUMENT", "message": "Input is too long. PRIVATE QUERY API_KEY",
                  "details": [{"fieldViolations": [{"field": "generation_config.max_output_tokens",
                                                  "description": "max_output_tokens is not supported"}]}]},
            503: {"status": "UNAVAILABLE", "message": "try again"},
        }
        create = flash.create_reranker_client
        for status, body in responses.items():
            with self.subTest(status=status):
                requests = []

                def send(request):
                    requests.append(request)
                    return httpx.Response(status, json={"error": body})

                def client(*args, **kwargs):
                    return create(*args, **{**kwargs, "transport": httpx.MockTransport(send)})

                with patch.object(flash, "create_reranker_client", side_effect=client):
                    result = probe(payload, ids, "API_KEY", self.quota, "interactions")
                self.assertEqual(len(requests), 1)
                self.assertEqual(result["error"]["http_status"], status)
                self.assertEqual(result["wire"][0]["transport_timeout_seconds"]["read"], 20)
                self.assertTrue(result["wire"][0]["input"]["matches_prepared_input"])
                self.assertFalse(result["wire"][0]["extra_parameters"]["continuation_token"])
                for private in ("PRIVATE QUERY", "PRIVATE TITLE", "API_KEY"):
                    self.assertNotIn(private, json.dumps(result))
                if status == 400:
                    diagnostic = result["attempts"][0]["google_diagnostic"]
                    self.assertEqual(diagnostic["google_status"], "INVALID_ARGUMENT")
                    self.assertIn("Input is too long", diagnostic["google_message"])
                    self.assertIn("max_output_tokens", diagnostic["fields"])

    def test_real_sdk_timeout_does_not_change_next_request_on_same_client(self):
        from backend.processing.gemini_video import HttpCounter

        requests = []

        def send(request):
            requests.append(request)
            if len(requests) == 1:
                self.clock.now += 7
                raise httpx.ReadTimeout("mock timeout", request=request)
            return httpx.Response(400, json={"error": {
                "status": "INVALID_ARGUMENT", "message": "Input is too long",
            }})

        client = flash.create_reranker_client(
            "fixture", 7, "interactions", HttpCounter(), transport=httpx.MockTransport(send),
        )
        self.addCleanup(client.close)
        self.addCleanup(lambda: self.runner.run(client.aio.aclose()))
        self.client = client
        engine = self.engine()
        with self.assertRaisesRegex(ExperimentError, "invalid_request"):
            self.assess(engine=engine)
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0].content, requests[1].content)
        self.assertAlmostEqual(requests[0].extensions["timeout"]["read"], 7, delta=.01)
        self.assertAlmostEqual(requests[1].extensions["timeout"]["read"], 4.5, delta=.01)
        self.assertEqual(self.attempts[0]["error"]["reason"], "timeout")
        self.assertEqual(self.attempts[1]["google_diagnostic"]["google_message"], "Input is too long")

    def test_diagnostic_profiles_isolate_sampling_schema_and_format(self):
        structured = flash.generation_config(10, "structured")
        legacy = flash.generation_config(10, "legacy-temperature")
        self.assertEqual(legacy.pop("temperature"), .1)
        self.assertEqual(structured, legacy)
        simple = flash.generation_config(10, "simple-schema")
        self.assertEqual(simple["response_json_schema"]["properties"]["scores"]["items"], {"type": "integer"})
        plain = flash.generation_config(10, "plain-json")
        self.assertNotIn("response_json_schema", plain)
        self.assertNotIn("response_mime_type", plain)
        interactions = flash.generation_config(10, "interactions")
        self.assertEqual(flash.generation_config(10), interactions)
        self.assertEqual(interactions["response_format"]["schema"], structured["response_json_schema"])
        self.assertFalse(interactions["store"])
        self.assertEqual(interactions["generation_config"], {"thinking_level": "minimal", "max_output_tokens": 128})

    def test_interactions_profile_uses_video_style_sdk_method(self):
        self.client.aio.interactions = SimpleNamespace(create=AsyncMock(return_value=SimpleNamespace(
            output_text='{"scores":[3,0]}', usage=SimpleNamespace(total_input_tokens=45, total_output_tokens=12),
        )))
        engine = flash.FlashLiteReranker(
            self.client, self.runner, self.quota, max_requests=1, rpm=15, profile="interactions",
        )
        self.assertEqual(self.assess(engine=engine), {"scores": [3, 0]})
        self.assertEqual(self.attempts[0]["input_tokens"], 45)
        self.client.aio.interactions.create.assert_awaited_once()
        self.api.assert_not_awaited()

    def test_fail_fast_after_two_http_400_records_and_preserve_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input"
            queries = [{"id": f"q{idx}", "query": f"Рецепт {idx}", "relevance": {"a": 3}} for idx in range(12)]
            write_json(source / "corpus.json", {"documents": [{"id": "a", "analysis": {"title": "Суп"}}]})
            write_json(source / "judgments.json", queries)
            write_json(source / "summary.json", {"completed": [{"configuration": "D"}], "error": None})
            write_json(source / "D.json", {
                "configuration": "D", "enriched": True, "model": "gemini-embedding-2", "dimension": 768,
                "queries": [{**query, "ranking": [{"id": "a", "score": .8}]} for query in queries],
            })
            self.api.side_effect = APIError(400, {"error": {"message": "temperature is not supported."}})
            result = evaluate_run(source, root / "output", root / "cache", self.engine(), provider="flash-lite")
            self.assertEqual(self.api.await_count, 2)
            self.assertEqual(result["stopped"]["reason"], "repeated_http_400")
            self.assertEqual(result["stopped"]["unattempted_queries"], 10)
            rows = json.loads((root / "output" / "rankings.json").read_text())
            self.assertEqual(rows[1]["flash_error"]["google_diagnostic"]["fields"], ["temperature"])
            self.assertEqual(rows[2]["flash_skip_reason"], "repeated_http_400")
            self.assertIsNone(rows[2]["strategies"]["R4"])

    def test_diagnostic_cli_sends_ten_candidates_once_with_fresh_client(self):
        from scripts import diagnose_flash_lite as cli

        client = Mock()
        client.aio.interactions.create = AsyncMock(return_value=response([3] + [0] * 9))
        client.aio.aclose = AsyncMock()
        with tempfile.TemporaryDirectory() as directory, patch.object(cli, "OUTPUT", Path(directory)), patch.object(
            flash, "create_reranker_client", return_value=client,
        ), patch.object(cli, "load_dotenv"), patch.dict(os.environ, {"GEMINI_API_KEY": "fixture"}), patch.object(
            cli, "SharedGeminiQuota",
        ), patch("sys.argv", ["diagnose_flash_lite", "--live"]), patch("builtins.print"):
            self.assertEqual(cli.main(), 0)
        client.aio.interactions.create.assert_awaited_once()
        sent = client.aio.interactions.create.call_args.kwargs
        self.assertEqual(len(json.loads(sent["input"])["candidates"]), 10)
        self.assertFalse(sent["automatic_continuation"])

    def test_targeted_cli_bypasses_cache_and_closes_fresh_client_per_query(self):
        from scripts import diagnose_flash_lite as cli

        queries = {
            name: flash.prompt_input(name, [{"id": "id", "analysis": {"title": "private text"}}])
            for name in ("title_jpan", "title_bunin")
        }
        clients = [Mock(), Mock()]
        for client, effect in zip(clients, (TimeoutError(), [response([3])]), strict=True):
            client.aio.interactions.create = AsyncMock(side_effect=effect)
            client.aio.aclose = AsyncMock()
        command = ["diagnose_flash_lite", "--live", "--source", "D", "--query-id", "title_jpan",
                   "--query-id", "title_bunin", "--bypass-cache"]
        with tempfile.TemporaryDirectory() as directory, patch.object(cli, "OUTPUT", Path(directory)), patch.object(
            flash, "create_reranker_client", side_effect=clients,
        ) as create, patch.object(cli, "saved_inputs", return_value=queries), patch.object(
            cli, "read_json",
        ) as read_cache, patch.object(cli, "load_dotenv"), patch.dict(os.environ, {"GEMINI_API_KEY": "fixture"}), patch.object(
            cli, "SharedGeminiQuota",
        ), patch("sys.argv", command), patch("builtins.print"):
            self.assertEqual(cli.main(), 1)
            read_cache.assert_not_called()
            self.assertEqual(create.call_count, 2)
            report = json.loads(next(Path(directory).glob("diagnostics/*.json")).read_text())
        self.assertEqual(report["queries"][0]["error"]["reason"], "timeout")
        self.assertEqual(report["queries"][1]["scores"], [3])
        for client, (payload, _) in zip(clients, queries.values(), strict=True):
            client.aio.interactions.create.assert_awaited_once()
            self.assertEqual(client.aio.interactions.create.call_args.kwargs["input"], payload)
            client.aio.aclose.assert_awaited_once()
            client.close.assert_called_once()

    def test_full_experiment_uses_diagnostic_limits_and_closes_clients_per_uncached_query(self):
        from scripts import reranking_experiment as cli

        doc = {"id": "a", "analysis": {"title": "Суп"}}
        queries = [
            {"id": identity, "query": identity, "relevance": {"a": 3},
             "original_candidates": [{"id": "a", "score": .8}]}
            for identity in ("error", "success", "cached")
        ]
        clients = [Mock(), Mock()]
        clients[0].aio.interactions.create = AsyncMock(side_effect=APIError(503))
        clients[1].aio.interactions.create = AsyncMock(return_value=response([3]))
        for client in clients:
            client.aio.aclose = AsyncMock()
        command = ["reranking_experiment", "--run-flash-lite", "--source", "D", "--rpm", "60000"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload, _ = flash.prompt_input("cached", [doc])
            write_json(root / "cache" / f"{flash.cache_key(payload)}.json", {"scores": [3]})
            with patch.object(cli, "OUTPUT", root), patch.object(cli, "load_run", return_value=({"a": doc}, queries)), patch.object(
                flash, "create_reranker_client", side_effect=clients,
            ) as create, patch.object(cli, "load_dotenv"), patch.dict(os.environ, {"GEMINI_API_KEY": "fixture"}), patch.object(
                cli, "SharedGeminiQuota",
            ) as quota, patch("sys.argv", command), patch("builtins.print"):
                self.assertEqual(cli.main(), 1)
                self.assertEqual(create.call_count, 2)
                self.assertEqual(quota.return_value.reserve.call_count, 2)
            report = json.loads(next(root.glob("*/summary.json")).read_text())
        limits = report["run_limits"]
        self.assertEqual(limits["deadline"], 25)
        self.assertEqual(limits["attempt_timeout"], 20)
        self.assertEqual(limits["retries"], 0)
        self.assertTrue(limits["fresh_client_per_request"])
        self.assertEqual(report["metrics"]["R5"]["queries_with_results"], 2)
        for client in clients:
            client.aio.interactions.create.assert_awaited_once()
            sent = client.aio.interactions.create.call_args.kwargs
            self.assertEqual(sent["timeout"], 20)
            self.assertFalse(sent["automatic_continuation"])
            client.aio.aclose.assert_awaited_once()
            client.close.assert_called_once()
