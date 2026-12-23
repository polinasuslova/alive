import multiprocessing
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import backend.processing.process_reel as processing
from backend.processing.gemini_quota import SharedGeminiQuota
from backend.processing.gemini_video import ExperimentError
from backend.storage.saves import content_path, instagram_identity, load_user_saves, telegram_identity
from backend.storage.yandex_storage import JsonStore
from test_gemini_experiment import ANALYSIS, APIError, response


REEL = "https://www.instagram.com/reel/Pipeline/?igsh=original"
RID, CANONICAL = instagram_identity(REEL)
VECTOR = [1.0] + [0.0] * 383


def claim_quota(path, release, queue):
    quota = SharedGeminiQuota(Path(path))
    release.wait(10)
    try:
        quota.reserve("test-model", 10, rpm=1, rpd=5, tpm=50)
    except ExperimentError as error:
        queue.put(error.reason)
    else:
        queue.put("ok")


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.store = JsonStore(local_root=self.root / "isolated")
        self.client = Mock()
        self.client.interactions.create.return_value = response()
        env = patch.dict(os.environ, {"GEMINI_API_KEY": "fixture-key", "ALIVE_EMBEDDING_MODEL": "e5"}, clear=True)
        self.addCleanup(env.stop)
        env.start()
        self.mocks = {}
        for name, options in (
            ("load_dotenv", {"return_value": False}),
            ("create_client", {"return_value": self.client}),
            ("download_reel", {"side_effect": self.download}),
            ("get_duration", {"return_value": 12}),
            ("make_embedding", {"return_value": VECTOR}),
            ("extract_frames_adaptive", {"side_effect": AssertionError("Gemini must not extract frames")}),
            ("transcribe_audio", {"side_effect": AssertionError("Gemini must not transcribe locally")}),
        ):
            mock = patch.object(processing, name, **options)
            self.addCleanup(mock.stop)
            self.mocks[name] = mock.start()

    @staticmethod
    def download(_url, directory, **_):
        path = directory / "reel.mp4"
        path.write_bytes(b"fixture video and sound")
        return path, {"title": "Original", "description": None, "uploader": "fixture"}

    def process(self, owner=101):
        return processing.process_reel(REEL, user_id=owner, store=self.store)

    def test_default_pipeline_deduplicates_before_download_and_calls_gemini_once(self):
        first = self.process()
        self.process()
        second = processing.process_reel(REEL + "&extra=1", user_id=202, store=self.store)
        self.mocks["download_reel"].assert_called_once()
        self.assertEqual(self.mocks["download_reel"].call_args.args[0], CANONICAL)
        self.client.interactions.create.assert_called_once()
        self.assertFalse(self.client.interactions.create.call_args.kwargs["store"])
        self.assertEqual(first["analysis"], second["analysis"])
        self.assertEqual(first["analysis_metadata"]["model"], "gemini-3.5-flash-lite")
        self.assertEqual(first["analysis"]["embedding"]["vector"], VECTOR)
        self.assertEqual(first["analysis_metrics"]["inference_api"]["api_calls"], 1)
        self.assertEqual(first["url"], REEL)
        self.assertNotIn("transcript", first)
        self.assertNotIn("frame_timestamps", first)
        self.assertFalse(self.mocks["download_reel"].call_args.args[1].exists())

    def test_production_public_and_telegram_default_to_gemini_embeddings(self):
        import numpy as np

        from backend.search import embedding_service

        vector = np.array([1.0] + [0.0] * 767, dtype=np.float32)
        video = self.root / "source.mp4"
        video.write_bytes(b"fixture")
        with patch.dict(os.environ, {"ALIVE_EMBEDDING_MODEL": embedding_service.GEMINI_MODEL}), patch.object(
            embedding_service, "_google_vector", return_value=(vector, {"api_calls": 1}),
        ) as embed:
            public = self.process()
            private = processing.process_uploaded_video(video, user_id=101, file_unique_id="stable",
                                                        file_id="fixture", store=self.store)
            self.process()
        self.assertEqual(embed.call_count, 2)
        for saved in (public, private):
            self.assertEqual(saved["embedding_metadata"]["provider"], "google")
            self.assertEqual(saved["analysis"]["embedding"]["model"], embedding_service.GEMINI_MODEL)
            self.assertEqual(len(saved["analysis"]["embedding"]["vector"]), 768)
        self.mocks["make_embedding"].assert_not_called()

    def test_two_users_job_overlap_runs_gemini_once(self):
        entered, release = threading.Event(), threading.Event()

        def inference(**_):
            entered.set()
            if not release.wait(5):
                raise TimeoutError("test release was not triggered")
            return response()

        self.client.interactions.create.side_effect = inference
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(self.process, 101)
            try:
                self.assertTrue(entered.wait(5))
                second = pool.submit(self.process, 202)
            finally:
                release.set()
            self.assertEqual(first.result(timeout=5)["analysis"], second.result(timeout=5)["analysis"])
        self.client.interactions.create.assert_called_once()
        self.mocks["download_reel"].assert_called_once()

    def test_telegram_file_id_and_namespace_remain_owner_scoped(self):
        video = self.root / "source.mp4"
        video.write_bytes(b"telegram fixture")
        for user, file_id in ((101, "first-file"), (101, "replacement"), (202, "second-owner")):
            processing.process_uploaded_video(video, user_id=user, file_id=file_id,
                                              file_unique_id="same-video", store=self.store)
        self.assertEqual(self.client.interactions.create.call_count, 2)
        self.assertEqual(self.store.entries("app:/content"), [])
        self.assertEqual(load_user_saves(self.store, 101)[0]["telegram_file_id"], "first-file")
        self.assertEqual(load_user_saves(self.store, 202)[0]["telegram_file_id"], "second-owner")
        self.assertIsNone(self.store.read(content_path(303, telegram_identity("same-video"), "telegram")))

    def test_pending_analysis_survives_embedding_failure_even_after_provider_switch(self):
        reference = content_path(101, RID, "instagram")
        self.mocks["make_embedding"].side_effect = [OSError("test"), VECTOR]
        with self.assertRaisesRegex(processing.VideoProcessingError, "поисковый индекс"):
            self.process()
        self.assertTrue(self.store.read(reference)["embedding_pending"])
        self.assertEqual(load_user_saves(self.store, 101), [])
        with patch.dict(os.environ, {"ALIVE_VIDEO_ANALYZER": "qwen"}):
            result = self.process()
        self.assertEqual(result["analysis_metadata"]["provider"], "gemini")
        self.assertNotIn("embedding_pending", self.store.read(reference))
        self.client.interactions.create.assert_called_once()

    def test_failed_storage_update_preserves_analysis_for_retry(self):
        with patch.object(self.store, "replace", side_effect=OSError("mock cloud failure")):
            with self.assertRaisesRegex(processing.VideoProcessingError, "сохранить результат"):
                self.process()
        self.assertTrue(self.store.read(content_path(101, RID, "instagram"))["embedding_pending"])
        self.process()
        self.client.interactions.create.assert_called_once()

    def test_failed_user_save_after_embedding_reuses_completed_result(self):
        real_create = self.store.create

        def write(path, data):
            if "/saves/" in path:
                raise OSError("mock cloud failure")
            return real_create(path, data)

        with patch.object(self.store, "create", side_effect=write):
            with self.assertRaises(processing.VideoProcessingError):
                self.process()
        self.assertFalse(self.store.read(content_path(101, RID, "instagram")).get("embedding_pending", False))
        self.process()
        self.client.interactions.create.assert_called_once()
        self.mocks["make_embedding"].assert_called_once()

    def test_manual_qwen_selection_and_no_fallback_on_gemini_error(self):
        with patch.object(processing, "_analyze_video", return_value={"analysis": ANALYSIS}) as qwen:
            self.client.interactions.create.side_effect = APIError(429)
            with self.assertRaisesRegex(processing.VideoProcessingError, "Лимит Gemini"):
                self.process()
            qwen.assert_not_called()
            self.assertEqual(load_user_saves(self.store, 101), [])
            with patch.dict(os.environ, {"ALIVE_VIDEO_ANALYZER": "qwen"}):
                self.process()
            qwen.assert_called_once()
        self.client.interactions.create.assert_called_once()

    def test_duration_and_invalid_json_fail_without_creating_content(self):
        self.mocks["get_duration"].return_value = 181
        with self.assertRaisesRegex(processing.VideoProcessingError, "180 секунд"):
            self.process()
        self.client.interactions.create.assert_not_called()
        self.mocks["get_duration"].return_value = 180
        self.client.files.upload.return_value = SimpleNamespace(name=None, state="ACTIVE", uri="fixture://video")
        self.client.interactions.create.return_value = response("bad")
        with self.assertRaisesRegex(processing.VideoProcessingError, "некорректный анализ"):
            self.process()
        self.assertIsNone(self.store.read(content_path(101, RID, "instagram")))
        self.client.files.delete.assert_called_once()

    def test_cleanup_error_does_not_discard_successful_analysis(self):
        self.mocks["get_duration"].return_value = 180
        self.client.files.upload.return_value = SimpleNamespace(name=None, state="ACTIVE", uri="fixture://video")
        self.client.files.delete.side_effect = APIError(403)
        result = self.process()
        self.assertEqual(result["analysis"]["embedding"]["vector"], VECTOR)
        error, = result["analysis_metrics"]["media_api"]["errors"]
        self.assertEqual(error["operation"], "delete")
        self.assertNotIn("file_name", error)


class SharedQuotaTests(unittest.TestCase):
    def test_two_processes_share_admission_budget(self):
        context = multiprocessing.get_context("spawn")
        release, queue = context.Event(), context.Queue()
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "quota.sqlite3")
            processes = [context.Process(target=claim_quota, args=(path, release, queue)) for _ in range(2)]
            for process in processes:
                process.start()
            try:
                release.set()
                self.assertCountEqual([queue.get(timeout=15), queue.get(timeout=15)], ["ok", "local_minute_limit"])
            finally:
                for process in processes:
                    process.join(5)
                    if process.is_alive():
                        process.terminate()
                        process.join(5)
                queue.close()

    def test_day_budget_and_cooldown_are_persistent(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "quota.sqlite3"
            clock = Mock(return_value=1_800_000_000.0)
            first = SharedGeminiQuota(path, clock=clock)
            second = SharedGeminiQuota(path, clock=clock)
            first.reserve("test", 90, rpm=2, rpd=2, tpm=100)
            with self.assertRaisesRegex(ExperimentError, "local_minute_limit"):
                second.reserve("test", 20, rpm=2, rpd=2, tpm=100)
            clock.return_value += 61
            first.pause("test", 60)
            with self.assertRaisesRegex(ExperimentError, "local_minute_limit"):
                second.reserve("test", 20, rpm=2, rpd=2, tpm=100)
            clock.return_value += 61
            second.reserve("test", 20, rpm=2, rpd=2, tpm=100)
            with self.assertRaisesRegex(ExperimentError, "local_daily_limit"):
                first.reserve("test", 20, rpm=2, rpd=2, tpm=100)
