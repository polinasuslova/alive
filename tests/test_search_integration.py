import asyncio
import json
import math
import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import requests

import backend.processing.process_reel as processing
from backend.search import embedding_service, flash_lite_reranker as flash
from backend.storage import yandex_storage
from backend.storage.saves import content_path, instagram_identity, save_content, telegram_identity
from backend.storage.yandex_storage import JsonStore
from test_gemini_experiment import APIError, response
from test_tracker_api import BOT_TOKEN, mini_app, signed_headers

with patch("dotenv.load_dotenv"):
    from frontend import telegram_bot


MODEL = embedding_service.GEMINI_MODEL
QUERY_VECTOR = [1.0] + [0.0] * 767


class ProductionSearchTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.store = JsonStore(local_root=self.root)
        stack.enter_context(patch.dict(os.environ, {"GEMINI_API_KEY": "fixture-key", "TELEGRAM_BOT_TOKEN": BOT_TOKEN},
                                       clear=True))
        stack.enter_context(patch.object(requests.sessions.Session, "request", side_effect=AssertionError("network")))
        stack.enter_context(patch.object(yandex_storage.JsonStore, "from_env", return_value=self.store))
        for module in (processing, embedding_service):
            stack.enter_context(patch.object(module, "load_dotenv", return_value=False))
        stack.enter_context(patch.object(mini_app, "_jobs", {}))
        self.api = mini_app.app.test_client()
        vectors = Mock()
        vectors.models.embed_content.return_value = SimpleNamespace(embeddings=[SimpleNamespace(values=QUERY_VECTOR)])
        self.embed = stack.enter_context(patch.object(embedding_service, "create_client", return_value=vectors))
        self.rerank_clients = []
        self.rerank_effects = iter(())
        self.rerank = stack.enter_context(patch.object(flash, "create_reranker_client", side_effect=self.rerank_client))

    def rerank_client(self, *_):
        client = Mock()
        client.aio.aclose = AsyncMock()
        outcome = next(self.rerank_effects)
        client.aio.interactions.create = AsyncMock(
            side_effect=outcome if isinstance(outcome, BaseException) else None,
            return_value=SimpleNamespace(output_text=outcome),
        )
        self.rerank_clients.append(client)
        return client

    def seed(self, title, similarity, owner=101):
        url = f"https://www.instagram.com/reel/{title}/"
        identity, _ = instagram_identity(url)
        vector = [similarity, math.sqrt(1 - similarity**2)] + [0.0] * 766
        save_content(
            self.store, owner, identity, "instagram", url, lambda: embedding_service.complete_content(
                {"analysis": {"title": title, "search_text": title}},
                model=MODEL, root=self.root, restored=(vector, None),
            ),
        )
        return identity

    def search(self, user_id=101, query="Найти идею"):
        return self.api.post("/api/search", headers=signed_headers(user_id), json={"query": query})

    def test_r4_sends_top_ten_without_threshold_and_sorts_by_score_then_cosine(self):
        for index in range(11):
            self.seed(f"Clip{index}", .95 - .08 * index)
        self.rerank_effects = iter(['{"scores":[0,1,1,1,1,1,1,3,0,3]}'])
        found = self.search()
        self.assertEqual(found.json["search_mode"], "reranked")
        self.assertEqual([item["title"] for item in found.json["results"]],
                         ["Clip7", "Clip9", "Clip1", "Clip2", "Clip3"])
        client, = self.rerank_clients
        sent = client.aio.interactions.create.call_args.kwargs
        self.assertEqual([item["title"] for item in json.loads(sent["input"])["candidates"]],
                         [f"Clip{index}" for index in range(10)])
        self.assertEqual(sent["generation_config"], {"thinking_level": "minimal", "max_output_tokens": 128})
        self.assertEqual(sent["timeout"], 20)
        self.assertFalse(sent["store"])
        self.assertFalse(sent["automatic_continuation"])
        client.aio.aclose.assert_awaited_once()
        client.close.assert_called_once()

    def test_failure_falls_back_without_caching_and_valid_empty_is_cached(self):
        high = self.seed("High", .9)
        self.seed("Low", .59)
        self.rerank_effects = iter([APIError(503), '{"scores":[true,0]}', '{"scores":[0,0]}'])
        for _ in range(2):
            degraded = self.search()
            self.assertEqual(degraded.json["search_mode"], "simplified")
            self.assertIn("Упрощённый поиск", degraded.json["message"])
            self.assertEqual([item["id"] for item in degraded.json["results"]], [high])
            self.assertEqual(list(self.root.glob("users/*/rerank_cache/*.json")), [])
        for _ in range(2):
            self.assertEqual(self.search().json, {"results": [], "search_mode": "reranked"})
        self.assertEqual(self.rerank.call_count, 3)
        for client in self.rerank_clients:
            client.aio.interactions.create.assert_awaited_once()
            client.aio.aclose.assert_awaited_once()

    def test_compatibility_and_empty_degraded_mode_are_distinct(self):
        identity = self.seed("Low", .2)
        self.rerank_effects = iter([TimeoutError()])
        degraded = self.search()
        self.assertEqual((degraded.status_code, degraded.json["search_mode"], degraded.json["results"]),
                         (200, "simplified", []))
        path = content_path(101, identity, "instagram")
        content = self.store.read(path)
        content["embedding_metadata"]["text_version"] = "stale"
        self.store.replace(path, content)
        self.assertEqual(self.search().status_code, 503)
        self.rerank.assert_called_once()

    def test_mini_app_and_bot_save_search_and_tracker_share_owner_and_quota(self):
        url = "https://www.instagram.com/reel/Integration/?igsh=fixture"
        public_id, _ = instagram_identity(url)
        private_id = telegram_identity("fixture-video")
        analyzer = Mock()
        analyzer.interactions.create.return_value = response()

        def download(_url, directory, **_):
            video = directory / "fixture.mp4"
            video.write_bytes(b"synthetic reel")
            return video, {"title": "Original", "description": None, "uploader": "fixture"}

        async def telegram_download(*, custom_path):
            custom_path.write_bytes(b"synthetic upload")

        message = SimpleNamespace(
            video=SimpleNamespace(file_id="private-file", file_unique_id="fixture-video"),
            document=None, caption="", reply_video=AsyncMock(),
            reply_text=AsyncMock(return_value=SimpleNamespace(edit_text=AsyncMock())),
        )
        update = SimpleNamespace(message=message, effective_user=SimpleNamespace(id=101))
        bot = SimpleNamespace(get_file=AsyncMock(return_value=SimpleNamespace(download_to_drive=telegram_download)))
        with patch.object(processing, "create_client", return_value=analyzer), patch.object(
            processing, "download_reel", side_effect=download,
        ) as downloaded, patch.object(processing, "get_duration", return_value=12), patch.object(
            mini_app._executor, "submit", side_effect=lambda fn, *args, **kwargs: fn(*args, **kwargs),
        ):
            for user, suffix in ((101, ""), (202, "&unique=1")):
                job = self.api.post("/api/process", headers=signed_headers(user), data={"url": url + suffix}).json
                result = self.api.get(f"/api/jobs/{job['job_id']}", headers=signed_headers(user)).json
                self.assertEqual((result["status"], result["result"]["id"]), ("done", public_id))
            for _ in range(2):
                asyncio.run(telegram_bot.handle_video(update, SimpleNamespace(bot=bot)))
        downloaded.assert_called_once()
        bot.get_file.assert_awaited_once()
        message.reply_video.assert_awaited_once()
        self.assertEqual(analyzer.interactions.create.call_count, 2)

        # Two video analyses have already reserved this model's quota on this host.
        with patch.dict(os.environ, {"ALIVE_FLASH_LITE_RPD": "2"}):
            self.assertEqual(self.search().json["search_mode"], "simplified")
            self.rerank.assert_not_called()
        self.rerank_effects = iter(['{"scores":[1,1]}', '{"scores":[1]}', '{"scores":[3]}'])
        for user, expected in ((101, {public_id, private_id}), (101, {public_id, private_id}), (202, {public_id})):
            found = self.search(user)
            self.assertEqual({item["id"] for item in found.json["results"]}, expected)
            self.assertNotIn("private-file", found.get_data(as_text=True))
        # Same payload and same public save for a third owner must miss owner 202's cache.
        save_content(self.store, 303, public_id, "instagram", url, Mock(side_effect=AssertionError("must reuse")))
        self.assertEqual(self.search(303).json["results"][0]["id"], public_id)
        self.assertEqual(self.rerank.call_count, 3)
        for user in (101, 202, 303):
            entries = list((self.root / "users" / str(user) / "rerank_cache").glob("*.json"))
            self.assertEqual(len(entries), 1)
            self.assertEqual(set(json.loads(entries[0].read_text())), {"scores"})
        denied = self.api.get("/api/saves", headers=signed_headers(202))
        self.assertEqual([item["id"] for item in denied.json["saves"]], [public_id])
        path = f"/api/saves/{private_id}"
        self.assertEqual(self.api.patch(path, headers=signed_headers(202), json={"status": "saved"}).status_code, 404)
        planned = self.api.patch(path, headers=signed_headers(), json={"status": "planned", "planned_date": "2027-01-03"})
        self.assertEqual(planned.json["planned_date"], "2027-01-03")


if __name__ == "__main__":
    unittest.main()
