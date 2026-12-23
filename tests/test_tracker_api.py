import hashlib
import hmac
import json
import multiprocessing
import os
import tempfile
import time
import unittest
from contextlib import ExitStack
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.parse import urlencode

import requests

import backend.processing.process_reel as processing
from backend.storage import yandex_storage
from backend.storage.saves import (
    content_path, instagram_identity, save_content, save_path, telegram_identity, update_tracker,
)
from backend.storage.yandex_storage import JsonStore
from scripts.migrate_saves import convert

with patch("dotenv.load_dotenv"):
    from frontend import mini_app


BOT_TOKEN = "12345:test-token"
REEL = "https://www.instagram.com/reel/Tracker42/?igsh=original"
REEL_ID, CANONICAL_URL = instagram_identity(REEL)
PRIVATE_ID = telegram_identity("private-file")
ANALYSIS = {
    "title": "Суп",
    "summary": "Рецепт",
    "search_text": "Быстрый суп",
    "embedding": {"model": processing.MODEL_NAME, "vector": [1.0] + [0.0] * 383},
}


def signed_headers(user_id=101, *, auth_date=None, token=BOT_TOKEN):
    fields = {
        "auth_date": str(int(time.time()) if auth_date is None else auth_date),
        "user": json.dumps({"id": user_id, "username": "shared_username"}),
        "query_id": "test-launch",
        "signature": "test-signature",
    }
    message = "\n".join(f"{key}={value}" for key, value in sorted(fields.items()))
    key = hmac.new(b"WebAppData", token.encode(), hashlib.sha256).digest()
    fields["hash"] = hmac.new(key, message.encode(), hashlib.sha256).hexdigest()
    return {"X-Telegram-Init-Data": urlencode(fields)}


def run_tracker_update(root, date, started, release, queue):
    store = JsonStore(local_root=Path(root))
    started.set()
    if not release.wait(20):
        raise TimeoutError("test release was not set")
    result = update_tracker(store, 101, REEL_ID, {"status": "done", "completed_date": date})
    queue.put(result["completed_date"])


class TrackerApiTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        stack.enter_context(patch.dict(os.environ, {"ALIVE_VIDEO_ANALYZER": "qwen", "ALIVE_EMBEDDING_MODEL": "e5"}))
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(patch.object(yandex_storage, "LOCAL_RESULTS_DIR", self.root))
        stack.enter_context(patch.object(yandex_storage, "_token", return_value=None))
        stack.enter_context(patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": BOT_TOKEN, "MINI_APP_DEV_MODE": "0"}))
        for method in ("request", "get", "put", "post"):
            stack.enter_context(patch.object(requests, method, side_effect=AssertionError("Unexpected external call")))
        self.client = mini_app.app.test_client()
        self.store = JsonStore(local_root=self.root)
        self.headers = signed_headers()
        self.path = f"/api/saves/{REEL_ID}"

    def seed_reel(self, user_id=101):
        return save_content(
            self.store, user_id, REEL_ID, "instagram", REEL,
            lambda: {"analysis": ANALYSIS, "canonical_url": CANONICAL_URL},
            note="existing metadata",
        )

    def seed_private(self, *, file_id="saved-file", media_type="document", user_id=101, content_id=PRIVATE_ID):
        return save_content(
            self.store, user_id, content_id, "telegram", None,
            lambda: {"analysis": ANALYSIS},
            telegram_file_id=file_id,
            telegram_file_unique_id="private-file",
            telegram_media_type=media_type,
        )

    def seed_legacy_tracker(self):
        reference = content_path(101, REEL_ID, "instagram")
        self.store.create(reference, {"content_id": REEL_ID, "source": "instagram", "analysis": ANALYSIS})
        self.store.create(save_path(101, REEL_ID), {
            "content_id": REEL_ID, "source": "instagram", "content_path": reference, "url": REEL,
        })
        return reference

    def patch_tracker(self, **fields):
        return self.client.patch(self.path, json=fields, headers=self.headers)

    def test_existing_unversioned_analysis_and_tracker_load_with_defaults(self):
        reference = self.seed_legacy_tracker()
        response = self.client.get("/api/saves", headers=self.headers)
        saved, = response.json["saves"]
        self.assertEqual(saved["status"], "saved")
        self.assertIsNone(saved["planned_date"])
        self.assertIsNone(saved["completed_date"])
        self.assertFalse(saved["tracker_initialized"])
        self.assertIsNone(saved["saved_at"])
        self.assertEqual(saved["url"], REEL)
        self.assertNotIn("analysis_metadata", self.store.read(reference))
        with patch.object(processing, "QWEN_MODEL", "future-model"), patch.object(
            processing, "download_reel", side_effect=AssertionError("Legacy analysis must be reused"),
        ):
            reused = processing.process_reel(REEL, user_id=202)
        self.assertEqual(reused["analysis"], ANALYSIS)
        self.assertNotIn("analysis_metadata", reused)

    def test_versions_follow_used_model_and_keep_existing_analysis_on_version_change(self):
        reply = Mock()
        reply.model_dump.return_value = {"search_text": "Быстрый суп", "title": "Суп"}
        with patch.object(processing, "download_reel", return_value=(
            self.root / "reel.mp4", {"title": None, "description": None, "uploader": "author"},
        )) as download, patch.object(processing, "get_duration", return_value=7), patch.object(
            processing, "extract_frames_adaptive", return_value=(["frame"], [1], "text"),
        ), patch.object(processing, "transcribe_audio", return_value="speech"), patch.object(
            processing, "analyze_reel", return_value=reply,
        ), patch.object(processing, "make_embedding", return_value=ANALYSIS["embedding"]["vector"]):
            first = processing.process_reel(REEL, user_id=101)
            with patch.object(processing, "QWEN_MODEL", "future-model"), patch.object(
                processing, "ANALYSIS_PROMPT_VERSION", 900,
            ):
                duplicate = processing.process_reel(REEL, user_id=202)
        download.assert_called_once()
        meta = first["analysis_metadata"]
        self.assertEqual(meta, duplicate["analysis_metadata"])
        self.assertEqual(meta["model"], processing.QWEN_MODEL)
        self.assertEqual(meta["provider"], processing.ANALYSIS_PROVIDER)
        self.assertEqual(meta["schema_version"], processing.ANALYSIS_SCHEMA_VERSION)
        self.assertEqual(meta["pipeline_version"], processing.ANALYSIS_PIPELINE_VERSION)
        self.assertEqual(meta["prompt_version"], processing.ANALYSIS_PROMPT_VERSION)
        self.assertEqual(datetime.fromisoformat(meta["analyzed_at"]).utcoffset(), timedelta(0))
        _, _, _, converted = convert({"url": REEL, "analysis": first["analysis"], "analysis_metadata": meta}, 101)
        self.assertEqual(converted["analysis_metadata"], meta)
        self.assertEqual(converted["analysis"]["embedding"], first["analysis"]["embedding"])

    def test_tracker_persists_across_devices_and_restart(self):
        self.seed_reel()
        planned = self.patch_tracker(status="planned", planned_date="2027-01-03")
        self.assertEqual(planned.status_code, 200)
        self.assertEqual(planned.json["planned_date"], "2027-01-03")
        fresh_device = mini_app.app.test_client()
        second_auth = signed_headers()
        with patch.object(mini_app, "_jobs", {}):
            fetched, = fresh_device.get("/api/saves", headers=second_auth).json["saves"]
        self.assertEqual(planned.json, fetched)
        self.assertEqual(self.store.read(save_path(101, REEL_ID))["note"], "existing metadata")
        self.assertEqual(self.store.read(content_path(101, REEL_ID, "instagram"))["analysis"], ANALYSIS)
        done = fresh_device.patch(self.path, headers=second_auth, json={
            "status": "done", "completed_date": "2027-01-03",
        }).json
        self.assertIsNone(done["planned_date"])
        self.assertEqual(done["completed_date"], "2027-01-03")
        undo = self.patch_tracker(status="saved").json
        self.assertIsNone(undo["completed_date"])

    def test_repeated_completion_keeps_one_date_and_skips_write(self):
        self.seed_reel()
        original = self.patch_tracker(status="done", completed_date="2027-01-03")
        with patch.object(JsonStore, "replace", side_effect=AssertionError("Repeated done must not write")):
            repeated = self.patch_tracker(status="done", completed_date="2027-01-04")
        self.assertEqual(original.json, repeated.json)
        self.assertEqual(repeated.json["completed_date"], "2027-01-03")

    def test_initialization_only_fills_legacy_tracker(self):
        self.seed_legacy_tracker()
        initial = self.patch_tracker(status="planned", planned_date="2027-01-03", initialize=True)
        self.assertEqual(initial.json["status"], "planned")
        self.patch_tracker(status="saved")
        stale = self.patch_tracker(status="done", completed_date="2027-01-03", initialize=True)
        self.assertEqual(stale.json["status"], "saved")

    def test_isolation_for_shared_content_and_foreign_private_content(self):
        self.seed_reel()
        self.seed_reel(user_id=202)
        self.seed_private(user_id=202)
        self.patch_tracker(status="done", completed_date="2027-01-03")
        other = signed_headers(202)
        foreign = f"/api/saves/{PRIVATE_ID}"
        own_saves = self.client.get("/api/saves?user_id=202", headers=self.headers).json["saves"]
        self.assertEqual([save["id"] for save in own_saves], [REEL_ID])
        other_saves = self.client.get("/api/saves", headers=other).json["saves"]
        self.assertEqual({save["status"] for save in other_saves}, {"saved"})
        self.assertEqual(self.client.patch(foreign, json={"status": "saved"}, headers=self.headers).status_code, 404)
        self.assertEqual(self.client.post(f"{foreign}/original", headers=self.headers).status_code, 404)

    def test_invalid_fields_dates_and_references_cannot_be_set(self):
        self.seed_reel()
        self.seed_private(user_id=202)
        before = self.store.read(save_path(101, REEL_ID))
        for fields in (
            {"status": "planned", "planned_date": "2027-02-30"},
            {"status": "done", "completed_date": "20270103"},
            {"status": "done", "completed_date": "2027-01-03", "user_id": 202},
            {"status": "saved", "content_path": content_path(202, PRIVATE_ID, "telegram")},
            {"status": "saved", "content_id": PRIVATE_ID},
            {"status": "saved", "url": "https://example.test/"},
            {"status": "saved", "telegram_file_id": "foreign"},
        ):
            self.assertEqual(self.patch_tracker(**fields).status_code, 400)
        self.assertEqual(self.store.read(save_path(101, REEL_ID)), before)
        rogue_path = save_path(101, PRIVATE_ID)
        self.store.create(rogue_path, self.store.read(save_path(202, PRIVATE_ID)))
        self.assertEqual(len(self.client.get("/api/saves", headers=self.headers).json["saves"]), 1)
        self.assertEqual(self.client.patch(f"/api/saves/{PRIVATE_ID}", json={"status": "saved"},
                                          headers=self.headers).status_code, 404)
        self.assertEqual(self.client.patch("/api/saves/..%5Cresults", json={"status": "saved"},
                                          headers=self.headers).status_code, 404)

    def test_write_failure_reports_error_and_retains_previous_local_json(self):
        self.seed_reel()
        before = self.store.read(save_path(101, REEL_ID))
        with patch.object(yandex_storage.os, "replace", side_effect=OSError("internal-write-detail")):
            with self.assertLogs(mini_app.app.logger, level="WARNING") as logs:
                response = self.patch_tracker(status="planned", planned_date="2027-01-03")
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("internal-write-detail", response.get_data(as_text=True) + str(logs.output))
        self.assertEqual(self.store.read(save_path(101, REEL_ID)), before)
        self.assertEqual(self.patch_tracker(status="planned", planned_date="2027-01-03").status_code, 200)

    def test_two_processes_update_one_save_without_counting_twice(self):
        self.seed_reel()
        context = multiprocessing.get_context("spawn")
        release = context.Event()
        queue = context.Queue()
        started = [context.Event(), context.Event()]
        children = [
            context.Process(target=run_tracker_update, args=(self.root, date, event, release, queue))
            for date, event in zip(("2027-01-03", "2027-01-04"), started)
        ]
        try:
            for child in children:
                child.start()
            for event in started:
                self.assertTrue(event.wait(20))
            release.set()
            dates = [queue.get(timeout=20) for _ in children]
            self.assertEqual(dates[0], dates[1])
            saved = self.store.read(save_path(101, REEL_ID))
            self.assertEqual(saved["completed_date"], dates[0])
            self.assertEqual(saved["note"], "existing metadata")
            self.assertEqual(saved["url"], REEL)
        finally:
            release.set()
            for child in children:
                if child.pid:
                    child.join(5)
                    if child.is_alive():
                        child.terminate()
                        child.join(5)
            queue.close()

    def test_search_result_original_link_telegram_file_and_unavailable_legacy_upload(self):
        old_id = "upload_" + "f" * 64
        self.seed_reel()
        self.seed_private()
        self.seed_private(file_id="web_deleted", content_id=old_id)
        with patch.object(mini_app, "retrieve_candidates", return_value=[]), patch.object(
            mini_app, "rank_search_results", return_value=([{"id": REEL_ID}, {"id": PRIVATE_ID}, {"id": old_id}], None),
        ):
            response = self.client.post("/api/search", headers=self.headers, json={"query": "суп"})
        link, telegram, unavailable = response.json["results"]
        self.assertEqual(link["url"], REEL)
        self.assertEqual(telegram["original"], "telegram")
        self.assertNotIn("telegram_file_id", telegram)
        self.assertEqual(unavailable["original"], "unavailable")
        direct = self.client.post(f"{self.path}/original", headers=self.headers)
        self.assertEqual(direct.json, {"url": REEL})
        with patch.object(requests, "post", return_value=Mock(status_code=200, **{"json.return_value": {"ok": True}})) as post:
            sent = self.client.post(f"/api/saves/{PRIVATE_ID}/original", headers=self.headers,
                                    json={"chat_id": 202, "document": "arbitrary"})
            self.assertEqual(sent.json, {"sent": True})
            self.assertTrue(post.call_args.args[0].endswith("/sendDocument"))
            self.assertEqual(post.call_args.kwargs["json"],
                             {"chat_id": 101, "document": "saved-file"})
        self.assertEqual(self.client.post(f"/api/saves/{old_id}/original", headers=self.headers).status_code, 404)

    def test_telegram_failure_does_not_expose_secrets(self):
        self.seed_private(media_type="video")
        with patch.object(requests, "post", side_effect=requests.Timeout(f"https://example.test/{BOT_TOKEN}")) as post:
            with self.assertLogs(mini_app.app.logger, level="WARNING") as logs:
                failed = self.client.post(f"/api/saves/{PRIVATE_ID}/original", headers=self.headers)
        self.assertEqual(failed.status_code, 502)
        self.assertNotIn(BOT_TOKEN, failed.get_data(as_text=True) + str(logs.output))
        self.assertTrue(post.call_args.args[0].endswith("/sendVideo"))

    def test_endpoints_require_signed_current_init_data(self):
        for method, path in (
            ("GET", "/api/session"), ("GET", "/api/saves"), ("PATCH", self.path),
            ("POST", f"{self.path}/original"), ("POST", "/api/process"),
            ("POST", "/api/search"), ("GET", "/api/jobs/unknown"),
        ):
            rejected = self.client.open(path, method=method)
            self.assertEqual(rejected.status_code, 401)
            self.assertEqual(rejected.headers["Cache-Control"], "no-store")
        now = int(time.time())
        for headers in (
            signed_headers(token="different-token"),
            signed_headers(auth_date=now - mini_app.INIT_DATA_MAX_AGE - 1),
            signed_headers(auth_date=now + mini_app.INIT_DATA_CLOCK_SKEW + 60),
            signed_headers(user_id="../101"),
            signed_headers(user_id=True),
            {"X-Telegram-Init-Data": self.headers["X-Telegram-Init-Data"] + "&user=duplicate"},
        ):
            self.assertEqual(self.client.get("/api/saves", headers=headers).status_code, 401)
        self.assertEqual(self.client.get("/api/session", headers=self.headers).json["user_key"], "101")

    def test_dev_mode_requires_local_request_and_never_accepts_bad_signature(self):
        with patch.dict(os.environ, {"MINI_APP_DEV_MODE": "1"}):
            self.assertEqual(self.client.get("/api/session").json["user_key"], "dev")
            self.assertEqual(self.client.get("/api/session", base_url="https://example.test").status_code, 401)
            self.assertEqual(self.client.get("/api/session", headers={
                "X-Forwarded-For": "192.0.2.1",
            }).status_code, 401)
            self.assertEqual(self.client.get("/api/session", headers=signed_headers(token="bad")).status_code, 401)

    def test_link_submission_uses_verified_owner(self):
        with patch.object(mini_app._executor, "submit") as submit:
            response = self.client.post("/api/process", headers=self.headers, data={"url": REEL, "user_id": "202"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(submit.call_args.kwargs, {"user_id": "101", "reel_url": REEL})


class CloudTrackerWriteTests(unittest.TestCase):
    def test_replace_requests_overwrite_and_raises_if_upload_fails(self):
        link = Mock(status_code=200, **{"json.return_value": {"href": "https://example.test/upload"}})
        failed = Mock(status_code=503)
        failed.raise_for_status.side_effect = requests.HTTPError("service unavailable")
        with tempfile.TemporaryDirectory() as directory:
            store = JsonStore(local_root=Path(directory), token="mock-token")
            with patch.object(requests, "request", return_value=link) as get_link, patch.object(
                requests, "put", return_value=failed,
            ) as upload:
                with self.assertRaises(requests.HTTPError):
                    store.replace(save_path(101, REEL_ID), {"status": "saved"})
            self.assertEqual(get_link.call_args.kwargs["params"]["overwrite"], "true")
            self.assertEqual(json.loads(upload.call_args.kwargs["data"]), {"status": "saved"})

    def test_accepted_upload_is_confirmed_by_rereading_the_new_json(self):
        link = Mock(status_code=200, **{"json.return_value": {"href": "https://example.test/upload"}})
        accepted = Mock(status_code=202)
        new = {"status": "done", "completed_date": "2027-01-03"}
        with tempfile.TemporaryDirectory() as directory:
            store = JsonStore(local_root=Path(directory), token="mock-token")
            with patch.object(requests, "request", return_value=link), patch.object(
                requests, "put", return_value=accepted,
            ), patch.object(store, "read", side_effect=[{"status": "saved"}, new]) as read, patch(
                "backend.storage.yandex_storage.time.sleep",
            ):
                store.replace(save_path(101, REEL_ID), new)
            self.assertEqual(read.call_count, 2)
            with patch.object(requests, "request", return_value=link), patch.object(
                requests, "put", return_value=accepted,
            ), patch.object(store, "read", return_value={"status": "saved"}), patch(
                "backend.storage.yandex_storage.time.sleep",
            ):
                with self.assertRaises(RuntimeError):
                    store.replace(save_path(101, REEL_ID), new)
