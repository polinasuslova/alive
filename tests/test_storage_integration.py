import io
import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from requests import HTTPError

import backend.processing.process_reel as processing
from backend.search.search import load_search_data
from backend.storage import yandex_storage
from backend.storage.saves import (
    content_path, instagram_identity, load_user_save, save_path, telegram_identity,
)
from backend.storage.yandex_storage import JsonStore, load_all_saves
from scripts.migrate_saves import migrate


REEL = "https://www.instagram.com/reel/Ab_C-1/"
CONTENT_ID, CANONICAL_URL = instagram_identity(REEL)
VECTOR = [1.0] + [0.0] * 383
ANALYSIS = {
    "title": "Суп",
    "summary": "Рецепт супа",
    "suggested_action": "Приготовить суп",
    "search_text": "Рецепт супа для семейного обеда.",
    "embedding": {"model": processing.MODEL_NAME, "vector": VECTOR},
}


def _process_worker(root, user_id, entered, release, started, finishing, results):
    os.environ["YANDEX_DISK_TOKEN"] = ""
    os.environ["ALIVE_VIDEO_ANALYZER"] = "qwen"
    os.environ["ALIVE_EMBEDDING_MODEL"] = "e5"
    yandex_storage.LOCAL_RESULTS_DIR = Path(root)
    started.set()

    def analyze(*args):
        with (Path(root) / "analyzed.log").open("a", encoding="utf-8") as log:
            log.write(f"{user_id}\n")
        entered.set()
        if not release.wait(25):
            raise TimeoutError("test release was not set")
        return {"analysis": ANALYSIS}

    def download(url, directory):
        return directory / "reel.mp4", {}

    with patch.object(processing, "_analyze_video", side_effect=analyze), patch.object(
        processing, "download_reel", side_effect=download,
    ):
        result = processing.process_reel(f"{REEL}?user={user_id}", user_id=user_id)
        finishing.set()
        results.put((user_id, result["analysis"]))


class LocalIntegrationTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        stack.enter_context(patch.dict(os.environ, {"ALIVE_VIDEO_ANALYZER": "qwen", "ALIVE_EMBEDDING_MODEL": "e5"}))
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(patch.object(yandex_storage, "LOCAL_RESULTS_DIR", self.root))
        stack.enter_context(patch.object(yandex_storage, "_token", return_value=None))
        self.http = stack.enter_context(patch("backend.storage.yandex_storage.requests.request"))
        self.http.side_effect = AssertionError("Unexpected external request")
        self.store = JsonStore(local_root=self.root)

    def fake_pipeline(self, stack):
        def fake_download(url, temp_dir):
            return temp_dir / "reel.mp4", {"title": None, "description": None, "uploader": "author"}

        def fake_analysis(*args):
            fields = {key: value for key, value in ANALYSIS.items() if key != "embedding"}
            return SimpleNamespace(model_dump=lambda: fields)

        download = stack.enter_context(patch.object(processing, "download_reel", side_effect=fake_download))
        duration = stack.enter_context(patch.object(processing, "get_duration", return_value=15))
        frames = stack.enter_context(patch.object(
            processing, "extract_frames_adaptive", return_value=(["frame"], [2], "OCR"),
        ))
        speech = stack.enter_context(patch.object(processing, "transcribe_audio", return_value="speech"))
        qwen = stack.enter_context(patch.object(processing, "analyze_reel", side_effect=fake_analysis))
        embed = stack.enter_context(patch.object(processing, "make_embedding", return_value=VECTOR))
        return download, duration, frames, speech, qwen, embed

    def test_public_first_duplicate_queries_and_reuse(self):
        with ExitStack() as stack:
            pipeline = self.fake_pipeline(stack)
            first = processing.process_reel(f"{REEL}?igsh=abc", user_id=101)
            own = processing.process_reel(f"{REEL}?igsh=xyz#fragment", user_id=101)
            other = processing.process_reel(f"{REEL}?source=other", user_id=202)
            pipeline[0].assert_called_once()
            self.assertEqual(pipeline[0].call_args.args[0], CANONICAL_URL)
            for stage in pipeline:
                self.assertEqual(stage.call_count, 1)
        self.assertEqual(first, own)
        self.assertEqual(first["analysis"], other["analysis"])
        self.assertEqual(other["url"], f"{REEL}?source=other")
        public_path = content_path(101, CONTENT_ID, "instagram")
        content = self.store.read(public_path)
        self.assertEqual(content["analysis"], ANALYSIS)
        self.assertEqual(content["canonical_url"], CANONICAL_URL)
        self.assertNotIn("saved_at", content)
        self.assertNotIn("url", content)
        self.assertEqual(self.store.entries("app:/content"), [f"{CONTENT_ID}.json"])
        for user in (101, 202):
            path = save_path(user, CONTENT_ID)
            save = self.store.read(path)
            self.assertEqual(save["content_path"], public_path)
            self.assertEqual(save["content_id"], CONTENT_ID)
            self.assertTrue(save["saved_at"])
            self.assertNotIn("analysis", save)
            self.assertEqual(len(self.store.entries(f"app:/users/{user}/saves")), 1)

    def test_case_sensitive_shortcodes_and_aliases(self):
        self.assertNotEqual(CONTENT_ID, instagram_identity(REEL.replace("Ab", "ab"))[0])
        self.assertEqual(CONTENT_ID, instagram_identity("https://m.instagram.com/reels/Ab_C-1")[0])
        with self.assertRaises(ValueError):
            instagram_identity("https://example.test/reel/Ab_C-1/")

    def test_private_telegram_unique_id_and_fallback_are_owner_scoped(self):
        file = self.root / "video.mp4"
        file.write_bytes(b"example")
        with ExitStack() as stack:
            download, _, _, _, qwen, _ = self.fake_pipeline(stack)
            first = processing.process_uploaded_video(
                file, user_id=101, file_unique_id="stable", file_id="replay", caption="private",
            )
            copy = processing.process_uploaded_video(
                file, user_id=101, file_unique_id="stable", file_id="new",
            )
            other = processing.process_uploaded_video(
                file, user_id=202, file_unique_id="stable", file_id="other",
            )
            web = processing.process_uploaded_video(file, user_id=101)
            self.assertEqual(web, processing.process_uploaded_video(file, user_id=101))
            processing.process_uploaded_video(file, user_id=202)
        self.assertEqual(first, copy)
        self.assertEqual(first["telegram_file_id"], "replay")
        self.assertEqual(other["telegram_file_id"], "other")
        self.assertIsNone(web["telegram_file_id"])
        self.assertIsNone(first["url"])
        self.assertEqual(first["caption"], "private")
        self.assertEqual(qwen.call_count, 4)
        download.assert_not_called()
        self.assertEqual(self.store.entries("app:/content"), [])
        self.assertEqual(load_all_saves(303), [])
        self.assertEqual(processing.find_telegram_save("stable", user_id=101), first)
        self.assertIsNone(processing.find_telegram_save("stable", user_id=303))

    def test_search_reads_only_owned_references_and_rejects_foreign_path(self):
        media = self.root / "video.mp4"
        media.write_bytes(b"private")
        with ExitStack() as stack:
            self.fake_pipeline(stack)
            processing.process_reel(REEL, user_id=101)
            processing.process_uploaded_video(media, user_id=202, file_unique_id="owner")
        private_id = telegram_identity("owner")
        foreign_save = self.store.read(save_path(202, private_id))
        self.store.create(save_path(101, private_id), foreign_save)
        with patch.object(JsonStore, "read", autospec=True, side_effect=JsonStore.read) as read:
            saves, matrix = load_search_data(101)
        self.assertEqual([save["_save_id"] for save in saves], [CONTENT_ID])
        np.testing.assert_array_equal(matrix[0], VECTOR)
        self.assertFalse(any("users/202/" in call.args[1] for call in read.call_args_list))
        self.assertIsNone(load_user_save(self.store, 101, private_id))
        with self.assertRaises(ValueError):
            load_all_saves("../202")

    def test_failed_embedding_leaves_no_save_or_analysis_and_can_retry(self):
        with ExitStack() as stack:
            *_, embed = self.fake_pipeline(stack)
            embed.side_effect = [RuntimeError("analysis failed"), VECTOR]
            with self.assertRaisesRegex(RuntimeError, "analysis failed"):
                processing.process_reel(REEL, user_id=101)
            self.assertIsNone(self.store.read(content_path(101, CONTENT_ID, "instagram")))
            self.assertEqual(load_all_saves(101), [])
            result = processing.process_reel(REEL, user_id=101)
        self.assertEqual(result["analysis"], ANALYSIS)

    def test_failed_save_write_reuses_stored_analysis_on_retry(self):
        path = save_path(101, CONTENT_ID)
        real_create = JsonStore.create

        def fail_save(store, destination, data):
            if destination == path:
                raise OSError("save write failed")
            return real_create(store, destination, data)

        with ExitStack() as stack:
            download, *_ = self.fake_pipeline(stack)
            with patch.object(JsonStore, "create", autospec=True, side_effect=fail_save):
                with self.assertRaisesRegex(OSError, "save write failed"):
                    processing.process_reel(REEL, user_id=101)
            self.assertIsNone(self.store.read(path))
            self.assertIsNotNone(self.store.read(content_path(101, CONTENT_ID, "instagram")))
            processing.process_reel(REEL, user_id=101)
            download.assert_called_once()

    def test_migration_dry_run_apply_and_conflicts(self):
        old = {"url": REEL, "analysis": ANALYSIS, "saved_at": "2025-03-04T11:00:00Z"}
        items = {
            "flat.json": old,
            "old_username/duplicate.json": {**old, "url": f"{REEL}?query=1"},
            "old_username/conflict.json": {**old, "analysis": {**ANALYSIS, "title": "Другое"}},
            "old_username/private.json": {
                "url": "telegram://file",
                "telegram_file_id": "file",
                "description": "private",
                "analysis": ANALYSIS,
            },
            "unassigned.json": old,
        }
        for name, data in items.items():
            self.store.create(f"app:/saves/{name}", data)
        owners = {
            "flat.json": {"user_id": 101},
            "old_username/duplicate.json": {"user_id": 202},
            "old_username/conflict.json": {"user_id": 303},
            "old_username/private.json": {"user_id": 101, "file_unique_id": "stable"},
        }
        target = JsonStore(local_root=self.root / "destination")
        dry = migrate(self.store, "app:/saves", target, owners, dry_run=True, report=Mock())
        self.assertEqual(dry, dict(copied=0, planned=3, unmapped=1, existing=0, conflicts=1, errors=0))
        self.assertFalse(target.local_root.exists())

        with patch.object(processing, "make_embedding", side_effect=AssertionError):
            applied = migrate(self.store, "app:/saves", target, owners, dry_run=False, report=Mock())
        self.assertEqual(applied["copied"], 3)
        self.assertEqual(applied["conflicts"], 1)
        self.assertEqual(target.entries("app:/content"), [f"{CONTENT_ID}.json"])
        result = load_user_save(target, 101, CONTENT_ID)
        self.assertEqual(result["analysis"], ANALYSIS)
        self.assertEqual(result["saved_at"], old["saved_at"])
        private = load_user_save(target, 101, telegram_identity("stable"))
        self.assertEqual(private["analysis"], ANALYSIS)
        self.assertIsNone(private["saved_at"])
        self.assertEqual(private["telegram_file_id"], "file")
        self.assertIsNone(load_user_save(target, 202, telegram_identity("stable")))
        self.assertEqual(self.store.read("app:/saves/unassigned.json"), old)
        for name, data in items.items():
            self.assertEqual(self.store.read(f"app:/saves/{name}"), data)
        before = {path: path.read_bytes() for path in target.local_root.rglob("*.json")}
        repeated = migrate(self.store, "app:/saves", target, owners, dry_run=False, report=Mock())
        self.assertEqual(repeated["existing"], 3)
        self.assertEqual(before, {path: path.read_bytes() for path in target.local_root.rglob("*.json")})

    def test_migration_rejects_inferred_owner_and_preserves_legacy_file_id(self):
        self.store.create("app:/saves/username/video.json", {
            "url": "telegram://playable", "analysis": ANALYSIS,
        })
        owners = {"username/video.json": {"user_id": "username"}}
        failed = migrate(self.store, "app:/saves", self.store, owners, dry_run=True, report=Mock())
        self.assertEqual(failed["errors"], 1)
        owners["username/video.json"]["user_id"] = 101
        migrate(self.store, "app:/saves", self.store, owners, dry_run=False, report=Mock())
        saved, = load_all_saves(101)
        self.assertEqual(saved["telegram_file_id"], "playable")
        self.assertEqual(saved["analysis"], ANALYSIS)
        self.assertTrue(saved["content_id"].startswith("telegram_legacy_"))

    def test_mini_app_uses_telegram_id_for_jobs_and_hides_private_file_id(self):
        with patch("dotenv.load_dotenv"):
            from frontend import mini_app

        with patch.object(mini_app, "_telegram_user", return_value={"id": 101, "username": "shared"}):
            self.assertEqual(mini_app.app.test_client().get("/api/session").json["user_key"], "101")
        mini_app._set_job("private-job", user_id="101", status="queued")
        with patch.object(mini_app, "process_reel", return_value={
            "_save_id": "private-id", "analysis": ANALYSIS, "url": None, "source": "telegram",
            "telegram_file_id": "private",
        }) as process:
            mini_app._run_processing("private-job", user_id="101", reel_url=REEL)
            process.assert_called_once_with(REEL, user_id="101")
        with patch.object(mini_app, "_telegram_user", return_value={"id": 202, "username": "shared"}):
            self.assertEqual(mini_app.app.test_client().get("/api/jobs/private-job").status_code, 404)
        with patch.object(mini_app, "_telegram_user", return_value={"id": 101, "username": "changed"}):
            client = mini_app.app.test_client()
            result = client.get("/api/jobs/private-job").json["result"]
            rejected = client.post("/api/process", data={"video": (io.BytesIO(b"video"), "clip.mp4")})
        self.assertEqual(result["id"], "private-id")
        self.assertEqual(result["original"], "telegram")
        self.assertIsNone(result["url"])
        self.assertNotIn("telegram_file_id", result)
        self.assertEqual(rejected.status_code, 400)
        self.assertIn("боту", rejected.json["error"])

    def test_two_processes_analyze_public_reel_once(self):
        context = multiprocessing.get_context("spawn")
        entered, release = context.Event(), context.Event()
        started_one, started_two = context.Event(), context.Event()
        finished_one, finished_two = context.Event(), context.Event()
        results = context.Queue()
        children = [
            context.Process(
                target=_process_worker,
                args=(str(self.root), user, entered, release, started, finished, results),
            )
            for user, started, finished in (
                (101, started_one, finished_one), (202, started_two, finished_two),
            )
        ]
        try:
            children[0].start()
            self.assertTrue(entered.wait(25))
            children[1].start()
            self.assertTrue(started_two.wait(25))
            self.assertFalse(finished_two.wait(0.3))
            self.assertEqual((self.root / "analyzed.log").read_text().splitlines(), ["101"])
            release.set()
            returned = dict(results.get(timeout=25) for _ in children)
            self.assertEqual(returned, {101: ANALYSIS, 202: ANALYSIS})
            self.assertEqual((self.root / "analyzed.log").read_text().splitlines(), ["101"])
            self.assertEqual(len(load_all_saves(101)), 1)
            self.assertEqual(len(load_all_saves(202)), 1)
        finally:
            release.set()
            for child in children:
                if child.pid is not None:
                    child.join(5)
                    if child.is_alive():
                        child.terminate()
                        child.join(5)
            results.close()

    def test_migration_cli_defaults_to_read_only(self):
        self.store.create("app:/saves/old.json", {"url": REEL, "analysis": ANALYSIS})
        manifest = self.root / "owners.json"
        manifest.write_text(json.dumps({"old.json": {"user_id": 101}}), encoding="utf-8")
        target = self.root / "target"
        result = subprocess.run(
            [sys.executable, "-m", "scripts.migrate_saves", "--source-local", str(self.root / "saves"),
             "--target-local", str(target), "--owners", str(manifest)],
            check=True, capture_output=True, text=True,
        )
        self.assertIn('"planned": 1', result.stdout)
        self.assertFalse(target.exists())


class YandexContractTests(unittest.TestCase):
    @staticmethod
    def response(status, data=None):
        response = Mock(status_code=status)
        response.json.return_value = data
        if status >= 400:
            response.raise_for_status.side_effect = HTTPError(str(status))
        return response

    def test_upload_path_folders_and_explicit_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            store = JsonStore(local_root=Path(directory), token="mock-token")
            url = "https://example.test/upload"
            reply = [self.response(201)] * 3 + [self.response(200, {"href": url})]
            with patch("backend.storage.yandex_storage.requests.request", side_effect=reply) as request, patch(
                "backend.storage.yandex_storage.requests.put", return_value=self.response(201),
            ) as upload:
                self.assertTrue(store.create("app:/users/101/saves/sample.json", {"value": 1}))
        self.assertEqual([call.kwargs["params"]["path"] for call in request.call_args_list], [
            "app:/users", "app:/users/101", "app:/users/101/saves", "app:/users/101/saves/sample.json",
        ])
        self.assertEqual(request.call_args.kwargs["params"]["overwrite"], "false")
        self.assertEqual(json.loads(upload.call_args.kwargs["data"]), {"value": 1})

    def test_cloud_lists_only_requested_owner_and_downloads_its_content(self):
        save = {
            "content_id": CONTENT_ID,
            "source": "instagram",
            "content_path": f"app:/content/{CONTENT_ID}.json",
            "url": REEL,
        }
        content = {"content_id": CONTENT_ID, "source": "instagram", "analysis": ANALYSIS}
        responses = [
            self.response(200, {"_embedded": {"items": [
                {"type": "file", "name": f"{CONTENT_ID}.json"},
                {"type": "dir", "name": "ignored"},
            ]}}),
            self.response(200, {"href": "https://example.test/save"}),
            self.response(200, {"href": "https://example.test/content"}),
        ]
        with patch.object(yandex_storage, "_token", return_value="mock-token"), patch(
            "backend.storage.yandex_storage.requests.request", side_effect=responses,
        ) as request, patch("backend.storage.yandex_storage.requests.get", side_effect=[
            self.response(200, save), self.response(200, content),
        ]):
            result, = load_all_saves(101)
        self.assertEqual(result["analysis"], ANALYSIS)
        self.assertEqual([call.kwargs["params"]["path"] for call in request.call_args_list], [
            "app:/users/101/saves", f"app:/users/101/saves/{CONTENT_ID}.json", save["content_path"],
        ])

    def test_missing_is_distinct_from_network_error(self):
        with tempfile.TemporaryDirectory() as directory:
            store = JsonStore(local_root=Path(directory), token="mock-token")
            with patch("backend.storage.yandex_storage.requests.request", side_effect=[
                self.response(404), self.response(503),
            ]):
                self.assertIsNone(store.read("app:/content/missing.json"))
                with self.assertRaises(HTTPError):
                    store.read("app:/content/unavailable.json")

    def test_existing_object_does_not_upload_again(self):
        with tempfile.TemporaryDirectory() as directory:
            store = JsonStore(local_root=Path(directory), token="mock-token")
            with patch("backend.storage.yandex_storage.requests.request", side_effect=[
                self.response(409), self.response(200, {"type": "dir"}), self.response(409),
            ]), patch("backend.storage.yandex_storage.requests.put") as upload:
                self.assertFalse(store.create("app:/content/sample.json", {"value": 1}))
            upload.assert_not_called()
