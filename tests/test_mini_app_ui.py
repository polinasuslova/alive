import os
import unittest
from unittest.mock import Mock, patch

import requests

from test_tracker_api import BOT_TOKEN, mini_app, signed_headers


class MiniAppUiTests(unittest.TestCase):
    def setUp(self):
        mini_app._bot_chat_url.cache_clear()
        self.addCleanup(mini_app._bot_chat_url.cache_clear)
        self.client = mini_app.app.test_client()
        self.enterContext(patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": BOT_TOKEN, "MINI_APP_DEV_MODE": "0"}))

    def test_assets_and_local_font_are_served(self):
        with self.client.get("/") as page:
            self.assertIn(b"/assets/mini-app.js", page.data)
        with self.client.get("/assets/inter-variable.woff2") as face:
            self.assertEqual(face.status_code, 200)
            self.assertTrue(face.data.startswith(b"wOF2"))
        with self.client.get("/assets/context-search.mjs") as module:
            self.assertIn("javascript", module.mimetype)
        with self.client.get("/assets/icons.svg") as sprite:
            self.assertEqual(sprite.status_code, 200)
            self.assertIn(b'id="calendar-days"', sprite.data)

    def test_bot_link_uses_existing_bot_only_after_authentication_and_caches(self):
        result = Mock(status_code=200, **{"json.return_value": {
            "ok": True, "result": {"is_bot": True, "username": "ExistingAliveBot"},
        }})
        with patch.object(mini_app.requests, "get", return_value=result) as lookup:
            self.assertEqual(self.client.get("/api/bot-link").status_code, 401)
            lookup.assert_not_called()
            for user in (101, 202):
                reply = self.client.get("/api/bot-link", headers=signed_headers(user))
                self.assertEqual(reply.json, {"url": "https://t.me/ExistingAliveBot"})
                self.assertEqual(reply.headers["Cache-Control"], "no-store")
            lookup.assert_called_once_with(f"https://api.telegram.org/bot{BOT_TOKEN}/getMe", timeout=4, allow_redirects=False)

    def test_bot_link_failure_keeps_token_out_of_response_and_is_retryable(self):
        bad = Mock(status_code=200, **{"json.return_value": {
            "ok": True, "result": {"is_bot": True, "username": "example.test/?bad"},
        }})
        with patch.object(mini_app.requests, "get", side_effect=[requests.Timeout(BOT_TOKEN), bad]) as lookup:
            for _ in range(2):
                reply = self.client.get("/api/bot-link", headers=signed_headers())
                self.assertEqual(reply.status_code, 503)
                self.assertNotIn(BOT_TOKEN, reply.get_data(as_text=True))
            self.assertEqual(lookup.call_count, 2)
