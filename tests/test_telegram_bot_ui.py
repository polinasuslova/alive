import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from telegram import File, Update
from telegram.error import BadRequest
from telegram.ext import ExtBot

from backend.storage.yandex_storage import JsonStore

with patch("dotenv.load_dotenv"):
    from frontend import telegram_bot


USER = {"id": 101, "first_name": "Пользователь", "is_bot": False}
BOT = {"id": 12345, "first_name": "Alive", "username": "FixtureAliveBot", "is_bot": True}
CHAT = {"id": USER["id"], "type": "private"}
WEB_APP = "https://alive.example.test/"
GREETING = (
    "<b>Привет! Я Alive 💜</b>\n\n"
    "Помогаю превращать сохранённые идеи в реальные действия.\n\n"
    "Просто отправь мне ссылку на Reels или видео — я проанализирую его и добавлю в твою библиотеку.\n\n"
    "В приложении ты сможешь находить идеи, подбирать их под настроение и отмечать реализованные."
)
RESULT = {"analysis": {"title": "Осенний чай", "summary": "Рецепт чая с яблоками"}}


class TelegramBotUiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.enterContext(patch.dict(os.environ, {"MINI_APP_URL": WEB_APP}))
        self.calls = []
        self.delete_failure = False
        self.enterContext(patch.object(ExtBot, "_do_post", autospec=True, side_effect=self.mock_api))
        self.app = telegram_bot.build_application("12345:fixture-token")
        await self.app.initialize()
        self.addAsyncCleanup(self.app.shutdown)
        self.calls.clear()

    async def mock_api(self, bot, endpoint, data, **kwargs):
        self.calls.append((endpoint, data))
        if endpoint == "getMe":
            return BOT
        if endpoint == "sendMessage":
            chat_id = data["chat_id"]
            return {"chat": {"id": chat_id, "type": "private" if chat_id > 0 else "group"}, "from": BOT,
                    "message_id": len(self.calls) + 10, "date": 1760000000, "text": data["text"]}
        if endpoint == "getFile":
            return {"file_id": data["file_id"], "file_unique_id": "unique-id", "file_path": "videos/fixture.mp4"}
        if endpoint == "deleteMessage" and self.delete_failure:
            raise BadRequest("Message cannot be deleted")
        if endpoint in {"deleteMessage", "answerCallbackQuery", "setChatMenuButton", "setMyCommands", "editMessageText"}:
            return True
        raise AssertionError(f"Unexpected Telegram call: {endpoint}")

    def message(self, **fields):
        return {"message_id": 1, "date": 1760000000, "chat": CHAT, "from": USER, **fields}

    async def dispatch(self, **fields):
        update = Update.de_json({"update_id": 1, **fields}, self.app.bot)
        await self.app.process_update(update)

    async def command(self, name, **fields):
        text = f"/{name}"
        await self.dispatch(message=self.message(
            text=text, entities=[{"type": "bot_command", "offset": 0, "length": len(text)}], **fields,
        ))

    def telegram_calls(self, endpoint):
        return [data for method, data in self.calls if method == endpoint]

    def assert_private_greeting(self):
        cleanup, greeting = self.telegram_calls("sendMessage")
        self.assertEqual(cleanup["reply_markup"].to_dict(), {"remove_keyboard": True})
        self.assertEqual(greeting["chat_id"], CHAT["id"])
        self.assertEqual(greeting["text"], GREETING)
        self.assertEqual(greeting["parse_mode"], "HTML")
        self.assertEqual(greeting["reply_markup"].to_dict(), {
            "inline_keyboard": [
                [{"text": "Открыть Alive", "web_app": {"url": WEB_APP}}],
                [{"text": "Перезапустить бота", "callback_data": "alive:restart"}],
            ],
        })

    async def test_start_formats_greeting_and_removes_reply_keyboard(self):
        await self.command("start")
        self.assert_private_greeting()
        self.assertEqual([method for method, _ in self.calls], ["sendMessage", "deleteMessage", "sendMessage"])

    async def test_startup_configures_global_menu_and_advertises_start(self):
        await self.app.post_init(self.app)
        menu, = self.telegram_calls("setChatMenuButton")
        self.assertIsNone(menu.get("chat_id"))
        self.assertEqual(menu["menu_button"].to_dict(), {
            "type": "web_app", "text": "Открыть Alive", "web_app": {"url": WEB_APP},
        })
        commands, = self.telegram_calls("setMyCommands")
        self.assertEqual([command.to_dict() for command in commands["commands"]],
                         [{"command": "start", "description": "Перезапустить бота"}])

    async def test_restart_replays_welcome_without_touching_user_data(self):
        with tempfile.TemporaryDirectory() as directory:
            store = JsonStore(local_root=Path(directory))
            path = "app:/users/101/saves/fixture.json"
            save = {"status": "done", "completed_date": "2026-12-24", "content_id": "fixture"}
            store.create(path, save)
            self.app._user_data[101]["progress"] = {"done": 4}
            with patch.object(telegram_bot, "find_telegram_save") as lookup, patch.object(
                telegram_bot, "process_reel",
            ) as reels, patch.object(telegram_bot, "process_uploaded_video") as uploaded, patch.object(
                JsonStore, "from_env", return_value=store,
            ) as access_store:
                await self.dispatch(callback_query={
                    "id": "restart-test", "from": USER, "chat_instance": "chat-1", "data": "alive:restart",
                    "message": self.message(text="Привет от Alive", **{"from": BOT}),
                })
            lookup.assert_not_called()
            reels.assert_not_called()
            uploaded.assert_not_called()
            access_store.assert_not_called()
            self.assertEqual(store.read(path), save)
            self.assertEqual(self.app.user_data[101], {"progress": {"done": 4}})
        self.assertEqual(self.calls[0][0], "answerCallbackQuery")
        self.assertEqual(self.calls[0][1]["callback_query_id"], "restart-test")
        self.assert_private_greeting()

    async def test_help_stays_available_and_cleanup_failure_does_not_hide_welcome(self):
        self.delete_failure = True
        await self.command("help")
        self.assert_private_greeting()

    async def test_start_in_group_does_not_send_private_chat_keyboard(self):
        await self.command("start", chat={"id": -101, "type": "group", "title": "Fixture group"})
        greeting, = self.telegram_calls("sendMessage")
        self.assertEqual(greeting["text"], GREETING)
        self.assertIsNone(greeting.get("reply_markup"))
        self.assertEqual(self.telegram_calls("deleteMessage"), [])

    async def test_video_and_video_document_work_without_prior_command(self):
        async def download(file, *, custom_path, **_):
            custom_path.write_bytes(b"fixture video")
            return custom_path

        def analyze(path, **metadata):
            self.assertEqual(path.read_bytes(), b"fixture video")
            self.assertEqual(metadata["user_id"], USER["id"])
            return RESULT

        with patch.object(File, "download_to_drive", autospec=True, side_effect=download), patch.object(
            telegram_bot, "find_telegram_save", return_value=None,
        ), patch.object(telegram_bot, "process_uploaded_video", side_effect=analyze) as uploaded:
            for kind, details in (
                ("video", {"width": 64, "height": 64, "duration": 1}),
                ("document", {"file_name": "fixture.mp4", "mime_type": "video/mp4"}),
            ):
                fields = {kind: {"file_id": f"{kind}-id", "file_unique_id": "unique-id", **details}}
                await self.dispatch(message=self.message(**fields))
            self.assertEqual([call.kwargs["media_type"] for call in uploaded.call_args_list], ["video", "document"])
        self.assertEqual([call["file_id"] for call in self.telegram_calls("getFile")], ["video-id", "document-id"])
        self.assertEqual([call["text"] for call in self.telegram_calls("sendMessage")],
                         ["Смотрю ролик и готовлю описание…"] * 2)
        self.assertEqual([call["text"] for call in self.telegram_calls("editMessageText")],
                         ["Сохранено в библиотеку 💜\n\nОсенний чай\nРецепт чая с яблоками"] * 2)

    async def test_reels_link_and_processing_error_keep_working(self):
        url = "https://www.instagram.com/reel/Fixture/?igsh=example"
        with patch.object(telegram_bot, "process_reel", side_effect=[
            RESULT, telegram_bot.VideoProcessingError("Не удалось скачать Reels"),
        ]) as reels:
            await self.dispatch(message=self.message(text="Обычный текст"))
            reels.assert_not_called()
            for _ in range(2):
                await self.dispatch(message=self.message(text=url))
            self.assertEqual(reels.call_count, 2)
            reels.assert_called_with(url, user_id=USER["id"])
        self.assertEqual([call["text"] for call in self.telegram_calls("editMessageText")], [
            "Сохранено в библиотеку 💜\n\nОсенний чай\nРецепт чая с яблоками", "Не удалось скачать Reels",
        ])
