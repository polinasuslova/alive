import base64
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from backend.processing.analysis_contract import ReelAnalysis
from backend.processing.gemini_video import (
    DEFAULT_MODEL, CallStats, ExperimentError, GeminiVideoAnalyzer, HttpCounter, VideoSettings,
    estimate_cost, read_usage,
)
from scripts import gemini_experiment as cli


ANALYSIS = {
    "title": "Суп",
    "category": "Еда",
    "summary": "Рецепт супа.",
    "tags": ["рецепт"],
    "mentioned_items": ["тыква"],
    "key_details": [],
    "suggested_action": "Приготовить суп.",
    "search_text": "В ролике показан рецепт супа. Он подойдёт для обеда.",
}


def usage(**overrides):
    return SimpleNamespace(**{
        "total_input_tokens": 1000, "total_cached_tokens": 200,
        "total_output_tokens": 100, "total_thought_tokens": 20,
        "total_tool_use_tokens": 30, "total_tokens": 1150,
        **overrides,
    })


def response(text=None, *, model=DEFAULT_MODEL, token_usage=None):
    return SimpleNamespace(
        model=model, status="completed", output_text=json.dumps(ANALYSIS) if text is None else text,
        created="2026-12-23T12:00:00Z", updated="2026-12-23T12:00:02Z",
        usage=usage() if token_usage is None else token_usage,
    )


class APIError(Exception):
    def __init__(self, code, details=None):
        super().__init__("raw provider payload could contain a secret")
        self.code = code
        self.details = details


class Clock:
    def __init__(self):
        self.now = 0.0
        self.waits = []

    def read(self):
        return self.now

    def sleep(self, seconds):
        self.waits.append(seconds)
        self.now += seconds


class GeminiTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.client.interactions.create.return_value = response()
        self.clock = Clock()

    def engine(self, **overrides):
        return GeminiVideoAnalyzer(self.client, clock=self.clock.read, sleep=self.clock.sleep, **overrides)

    def test_inline_whole_original_file_with_static_and_schema(self):
        engine = self.engine()
        settings = VideoSettings(DEFAULT_MODEL)
        stats = CallStats()
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "clip.mp4"
            original = b"original video and audio"
            video.write_bytes(original)
            with engine.media(video, len(original), 7, "video/mp4", stats) as (media, transport):
                result = engine.analyze(media, "описание автора", 7, settings, stats)
            self.assertTrue(video.exists())
        request = self.client.interactions.create.call_args.kwargs
        part, text = request["input"]
        self.assertEqual(transport, "inline")
        self.assertEqual(base64.b64decode(part["data"]), original)
        self.assertEqual(part["processing"], {"type": "static", "fps": 1.0, "content_layers": ["frames", "audio"]})
        self.assertEqual(part["resolution"], "low")
        self.assertEqual(request["response_format"]["schema"], ReelAnalysis.model_json_schema())
        self.assertFalse(request["store"])
        self.assertIn("целое видео", text["text"])
        self.assertIn("описание автора", text["text"])
        self.assertIn("в каких ситуациях сохранёнка", text["text"])
        self.assertNotIn("OCR", text["text"])
        self.assertEqual(result["analysis"], ANALYSIS)
        self.assertEqual(result["validation"], "valid")
        self.assertEqual(result["analysis_metadata"]["model"], DEFAULT_MODEL)
        self.assertEqual(result["server_interaction_seconds"], 2)
        self.client.files.upload.assert_not_called()

    def test_model_settings_reject_unavailable_combinations(self):
        for model in (DEFAULT_MODEL, "gemini-4-hydrogen", "gemini-helium", "gemini-3.8-flash"):
            for mode in ("agentic", "auto"):
                part = VideoSettings(model, mode).video_part({"uri": "files/test"})
                self.assertEqual(part["processing"], mode)
                self.assertNotIn("resolution", part)
        self.assertEqual(VideoSettings(DEFAULT_MODEL, "static", 2, "high").video_part({})["processing"]["fps"], 2)
        for args in (
            ("gemini-3.1-flash-lite", "agentic"), ("gemini-3.1-flash-lite", "auto"),
            (DEFAULT_MODEL, "auto", 2), (DEFAULT_MODEL, "agentic", 2), (DEFAULT_MODEL, "static", 60),
            (DEFAULT_MODEL, "static", 1, "ultra_high"), ("not-confirmed",),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                VideoSettings(*args)
        self.client.interactions.create.assert_not_called()

    def test_invalid_structured_json_preserves_usage_and_does_not_retry(self):
        self.client.interactions.create.side_effect = [
            response("not json"), response(json.dumps({**ANALYSIS, "tags": ["tag"] * 13})),
        ]
        for _ in range(2):
            stats = CallStats()
            result = self.engine().analyze({}, None, 2, VideoSettings(DEFAULT_MODEL), stats)
            self.assertEqual(result["validation"], "invalid_json_or_schema")
            self.assertIsNone(result["analysis"])
            self.assertEqual(result["usage"]["thinking"], 20)
            self.assertEqual(result["tokens_per_video_second"], 575)
            self.assertEqual(stats.calls["analysis"], 1)

    def test_503_retries_are_counted_and_default_budget_does_not_retry(self):
        settings = VideoSettings(DEFAULT_MODEL)
        self.client.interactions.create.side_effect = [APIError(503), response()]
        stats = CallStats()
        result = self.engine(max_requests=2).analyze({}, None, 3, settings, stats)
        self.assertEqual(result["validation"], "valid")
        self.assertEqual(stats.retries, 1)
        self.assertEqual(stats.calls["analysis"], 2)
        self.assertEqual(stats.errors[0]["reason"], "unavailable")
        self.client.interactions.create.side_effect = [APIError(503), response()]
        stats = CallStats()
        with self.assertRaisesRegex(ExperimentError, "unavailable"):
            self.engine().analyze({}, None, 3, settings, stats)
        self.assertEqual(stats.retries, 0)
        self.assertEqual(stats.calls["analysis"], 1)

    def test_429_daily_or_unspecified_quota_stops_without_retry(self):
        details = {"error": {"details": [
            {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
             "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel"}]},
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "5s"},
        ]}}
        for detail in (None, details):
            self.client.interactions.create.reset_mock()
            self.client.interactions.create.side_effect = APIError(429, detail)
            with self.assertRaisesRegex(ExperimentError, "quota_or_rate_limit"):
                self.engine(max_requests=3).analyze({}, None, 3, VideoSettings(DEFAULT_MODEL), CallStats())
            self.client.interactions.create.assert_called_once()

    def test_429_with_retry_hint_and_no_daily_limit_waits(self):
        hint = [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "4.5s"}]
        self.client.interactions.create.side_effect = [APIError(429, hint), response()]
        stats = CallStats()
        result = self.engine(max_requests=2).analyze({}, None, 3, VideoSettings(DEFAULT_MODEL), stats)
        self.assertEqual(self.clock.waits[0], 4.5)
        self.assertEqual(stats.retries, 1)
        self.assertEqual(result["validation"], "valid")

    def test_access_denied_and_timeout_are_sanitized(self):
        for failure, reason in ((APIError(403), "access_denied"), (TimeoutError("secret"), "timeout")):
            self.client.interactions.create.side_effect = failure
            with self.assertRaisesRegex(ExperimentError, f"^{reason}$"):
                self.engine().analyze({}, None, 3, VideoSettings(DEFAULT_MODEL), CallStats())

    def test_files_are_polled_reused_and_deleted_even_after_invalid_reply(self):
        files = self.client.files
        files.upload.side_effect = lambda *, file, config: SimpleNamespace(
            name=config["name"], state="PROCESSING", uri=None,
        )
        files.get.side_effect = lambda *, name: SimpleNamespace(name=name, state="ACTIVE", uri="uri://video")
        self.client.interactions.create.return_value = response("bad")
        engine = self.engine(max_requests=2)
        shared = CallStats()
        with engine.media(Path("file.mp4"), 16_000_000, 30, "video/mp4", shared) as (media, transport):
            for mode in ("static", "agentic"):
                engine.analyze(media, None, 30, VideoSettings(DEFAULT_MODEL, mode), CallStats())
        self.assertEqual(transport, "files")
        name = files.upload.call_args.kwargs["config"]["name"]
        files.get.assert_called_once_with(name=name)
        files.delete.assert_called_once_with(name=name)
        self.assertEqual(shared.calls, {"upload": 1, "file_status": 1, "delete": 1})
        self.assertTrue(all(call.kwargs["input"][0]["uri"] == "uri://video"
                            for call in self.client.interactions.create.call_args_list))

    def test_upload_timeout_cleans_requested_name(self):
        self.client.files.upload.side_effect = TimeoutError("possibly created")
        self.client.files.delete.side_effect = APIError(404)
        stats = CallStats()
        with self.assertRaisesRegex(ExperimentError, "timeout"):
            with self.engine().media(Path("file.mp4"), 16_000_000, 30, "video/mp4", stats):
                self.fail("Upload must not continue")
        name = self.client.files.upload.call_args.kwargs["config"]["name"]
        self.client.files.delete.assert_called_once_with(name=name)
        self.client.files.upload.assert_called_once()

    def test_files_poll_budget_reserves_cleanup_and_times_out(self):
        for options, reason in (
            ({"max_api_calls": 3}, "api_call_budget_exhausted"),
            ({"file_wait": 1}, "file_processing_timeout"),
        ):
            self.client.files.reset_mock()
            self.client.files.upload.side_effect = lambda *, file, config: SimpleNamespace(
                name=config["name"], state="PROCESSING", uri=None,
            )
            self.client.files.get.return_value = SimpleNamespace(state="PROCESSING")
            with self.assertRaisesRegex(ExperimentError, reason):
                with self.engine(**options).media(Path("file.mp4"), 16_000_000, 30, "video/mp4", CallStats()):
                    self.fail("File must never become active")
            self.client.files.delete.assert_called_once()

    def test_cost_does_not_double_count_cache_or_thinking_and_obeys_price_date(self):
        counts = read_usage(usage())
        self.assertEqual(estimate_cost(DEFAULT_MODEL, counts, "2026-12-23")["usd"], 0.000555)
        before = estimate_cost("gemini-3.8-flash", counts, "2026-12-31")["usd"]
        after = estimate_cost("gemini-3.8-flash", counts, "2027-01-01")["usd"]
        self.assertEqual(after, before * 2)
        self.assertIsNone(estimate_cost("new-model", counts, "2026-12-31")["usd"])
        self.assertEqual(estimate_cost(DEFAULT_MODEL, {**counts, "total": 123}, "2026-12-23")["reason"],
                         "inconsistent_token_counts")

    def test_mixed_modality_price_requires_complete_breakdown(self):
        model = "gemini-3.1-flash-lite"
        incomplete = estimate_cost(model, read_usage(usage()), "2026-12-23")
        self.assertEqual(incomplete["reason"], "missing_input_modality_breakdown")

        def modality(name, count):
            return SimpleNamespace(modality=name, tokens=count)

        counts = read_usage(usage(
            input_tokens_by_modality=[modality("video", 800), modality("audio", 200)],
            cached_tokens_by_modality=[modality("video", 150), modality("audio", 50)],
            tool_use_tokens_by_modality=[modality("audio", 30)],
        ))
        self.assertEqual(estimate_cost(model, counts, "2026-12-23")["usd"], 0.00043875)

    def test_http_requests_are_counted_separately_from_sdk_calls(self):
        counter = HttpCounter()

        def mock_upload(*, file, config):
            counter.observe(None)
            counter.observe(None)
            return SimpleNamespace(name=config["name"], state="ACTIVE", uri="files://fixture")

        self.client.files.upload.side_effect = mock_upload
        stats = CallStats()
        with self.engine(http_counter=counter).media(Path("file.mp4"), 16_000_000, 5, "video/mp4", stats):
            pass
        self.assertEqual(stats.calls, {"upload": 1, "delete": 1})
        self.assertEqual(stats.http_requests, 2)

    def test_quota_guard_prevents_excess_rpd_and_waits_for_rpm(self):
        engine = self.engine(max_requests=4, rpm=1, rpd=2)
        for _ in range(2):
            engine.analyze({}, None, 2, VideoSettings(DEFAULT_MODEL), CallStats())
        self.assertEqual(self.clock.waits, [60])
        with self.assertRaisesRegex(ExperimentError, "local_daily_limit"):
            engine.analyze({}, None, 2, VideoSettings(DEFAULT_MODEL), CallStats())


class CliTests(unittest.TestCase):
    def test_run_writes_csv_json_reuses_download_and_cleans_up_without_storage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            downloads = []

            def download(url, path, *, logger):
                video = path / "reel.mp4"
                video.write_bytes(b"untouched source")
                downloads.append(video)
                return video, {"description": "caption"}

            client = Mock()
            client.files.upload.side_effect = lambda *, file, config: SimpleNamespace(
                name=config["name"], state="ACTIVE", uri="uri://file",
            )
            client.interactions.create.side_effect = [response(), response(model="gemini-helium")]
            sources = cli.resolve_sources([
                "https://www.instagram.com/reel/Fixture/?igsh=a",
                "https://www.instagram.com/reel/Fixture/?igsh=b",
            ])
            with patch.object(cli, "download_reel", side_effect=download) as fetch, patch.object(
                cli, "get_duration", return_value=8,
            ), patch("backend.storage.yandex_storage.JsonStore.from_env", side_effect=AssertionError("production storage")):
                output, status = cli.run(GeminiVideoAnalyzer(client, max_requests=2), sources, [
                    VideoSettings(DEFAULT_MODEL), VideoSettings("gemini-helium"),
                ], 180, root)
            self.assertEqual(status, 0)
            fetch.assert_called_once()
            client.files.upload.assert_called_once()
            client.files.delete.assert_called_once()
            self.assertFalse(downloads[0].exists())
            with (output / "summary.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 2)
            result = json.loads((output / rows[0]["result_file"]).read_text())
            self.assertEqual(rows[1]["actual_model"], "gemini-helium")
            self.assertEqual(rows[0]["source_url"], sources[0][2])
            self.assertEqual(result["analysis"], ANALYSIS)
            self.assertEqual(json.loads((output / "run.json").read_text())["api_calls"], 4)
            self.assertFalse(list(output.rglob("*.mp4")))

    def test_long_file_is_rejected_without_cutting_or_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "video.mp4"
            source.write_bytes(b"not cut")
            client = Mock()
            with patch.object(cli, "get_duration", return_value=181):
                output, status = cli.run(GeminiVideoAnalyzer(client), cli.resolve_sources([str(source)]),
                                         [VideoSettings(DEFAULT_MODEL)], 180, root)
            self.assertEqual(status, 1)
            self.assertTrue(source.exists())
            self.assertEqual(client.mock_calls, [])
            self.assertIn("video_exceeds_duration_limit", (output / "summary.csv").read_text())

    def test_batch_requires_explicit_request_cap_before_creating_client(self):
        url = "https://www.instagram.com/reel/Fixture/"
        with patch.object(sys, "argv", ["gemini_experiment", "analyze", url, "--preset", "A", "--preset", "B"]), patch(
            "sys.stderr",
        ), patch.object(cli, "create_client", side_effect=AssertionError("must not create a client")):
            with self.assertRaises(SystemExit) as error:
                cli.main()
        self.assertEqual(error.exception.code, 2)
