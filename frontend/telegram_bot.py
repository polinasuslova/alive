"""Telegram interface for Alive.

Run with: python -m frontend.telegram_bot
"""

import asyncio
import logging
import os
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv
from telegram import KeyboardButton, ReplyKeyboardMarkup, Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from backend.processing.process_reel import process_reel, process_uploaded_video
from backend.search.search import (
    load_search_data,
    retrieve_candidates,
    rerank_candidates,
)


BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


HELP = (
    "Привет! Я Alive ✨\n\n"
    "Я сохраняю видео и ссылки на Instagram Reels, кратко описываю, что в них происходит, и добавляю их в твою коллекцию.\n\n"
    "Потом напиши обычным сообщением, что хочешь найти — например: «Что приготовить на ужин?». Я подберу подходящие видео из твоих сохранёнок."
)

ADD_VIDEO_BUTTON = "🎬 Добавить видео"
SEARCH_BUTTON = "🔎 Найти видео"


def main_keyboard() -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        [[KeyboardButton(ADD_VIDEO_BUTTON), KeyboardButton(SEARCH_BUTTON)]],
        resize_keyboard=True,
        input_field_placeholder="Выбери действие",
    )


def storage_user_key(update: Update) -> str:
    """Use Telegram username for folders, falling back to stable user ID."""
    user = update.effective_user
    return user.username or str(user.id)


def is_instagram_reel_url(value: str) -> bool:
    """Return True for Instagram Reel links sent as a text message."""
    try:
        parsed = urlparse(value)
    except ValueError:
        return False

    host = parsed.netloc.lower().removeprefix("www.")
    parts = [part for part in parsed.path.split("/") if part]
    return (
        host in {"instagram.com", "m.instagram.com"}
        and len(parts) >= 2
        and parts[0].lower() in {"reel", "reels"}
    )


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    context.user_data["mode"] = None
    await update.message.reply_text(HELP, reply_markup=main_keyboard())


async def handle_button(update: Update, context: ContextTypes.DEFAULT_TYPE):
    choice = (update.message.text or "").strip()

    if choice == ADD_VIDEO_BUTTON:
        context.user_data["mode"] = "upload"
        await update.message.reply_text(
            "Хорошо! Пришли видео или отправь ссылку на Instagram Reels 🎬",
            reply_markup=main_keyboard(),
        )
        return

    if choice == SEARCH_BUTTON:
        context.user_data["mode"] = "search"
        await update.message.reply_text(
            "Напиши, какое видео хочешь найти. Например: «Чем бы заняться сегодня вечером?» 🔎",
            reply_markup=main_keyboard(),
        )


async def handle_video(update: Update, context: ContextTypes.DEFAULT_TYPE):
    message = update.message
    user_id = storage_user_key(update)
    media = message.video or message.document
    if not media:
        return

    if message.document and not (message.document.mime_type or "").startswith("video/"):
        await message.reply_text("Пришли именно видео-файл 🎬")
        return

    await message.chat.send_action(ChatAction.TYPING)
    status = await message.reply_text(
        "Видео получил. Смотрю, что в нём происходит, и сохраняю описание — "
        "это может занять несколько минут…"
    )

    suffix = ".mp4"
    if message.document and message.document.file_name:
        suffix = Path(message.document.file_name).suffix or suffix

    temp_path = None
    try:
        telegram_file = await context.bot.get_file(media.file_id)
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
            temp_path = Path(temp.name)
        await telegram_file.download_to_drive(custom_path=temp_path)

        result = await asyncio.to_thread(
            process_uploaded_video,
            temp_path,
            file_id=media.file_id,
            caption=message.caption or "",
            user_id=user_id,
        )
        analysis = result["analysis"]
        title = analysis.get("title", "Без названия")
        summary = analysis.get("summary", "")
        await status.edit_text(
            f"Готово ✅\n\n{title}\n{summary}\n\n"
            "Видео добавлено в коллекцию. Нажми «🔎 Найти видео», чтобы выполнить поиск."
        )
    except Exception:
        logger.exception("Ошибка обработки Telegram-видео")
        await status.edit_text(
            "Не получилось обработать видео 😔 Проверь, что файл не повреждён, и попробуй ещё раз."
        )
    finally:
        if temp_path:
            temp_path.unlink(missing_ok=True)


async def handle_query(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = (update.message.text or "").strip()
    user_id = storage_user_key(update)
    if not query:
        return

    if is_instagram_reel_url(query):
        status = await update.message.reply_text(
            "Ссылку на Instagram Reels получил. Загружаю ролик и описываю его содержание — "
            "это может занять несколько минут…"
        )
        try:
            result = await asyncio.to_thread(process_reel, query, user_id=user_id)
            analysis = result.get("analysis", {})
            title = analysis.get("title", "Без названия")
            summary = analysis.get("summary", "")
            await status.edit_text(
                f"Готово ✅\n\n{title}\n{summary}\n\n"
                "Reels добавлен в коллекцию. Нажми «🔎 Найти видео», чтобы выполнить поиск."
            )
        except Exception:
            logger.exception("Ошибка обработки Instagram Reels")
            await status.edit_text(
                "Не получилось обработать этот Instagram Reels. "
                "Проверь ссылку и доступность ролика, затем попробуй ещё раз 😔"
            )
        return

    status = await update.message.reply_text("Ищу подходящие сохранёнки… 🔎")
    try:
        saves, matrix = await asyncio.to_thread(load_search_data, user_id)
        candidates = await asyncio.to_thread(
            retrieve_candidates, query, saves, matrix, 10
        )
        results = await asyncio.to_thread(
            rerank_candidates, query, candidates, 3
        )
    except ValueError:
        await status.edit_text("Пока нет сохранённых видео для поиска. Пришли первое видео 🎬")
        return
    except Exception:
        logger.exception("Ошибка поиска")
        await status.edit_text("Не удалось выполнить поиск. Попробуй ещё раз чуть позже.")
        return

    await status.delete()
    context.user_data["mode"] = None
    if not results:
        await update.message.reply_text(
            "Ничего подходящего не нашёл. Попробуй изменить запрос 🥺",
            reply_markup=main_keyboard(),
        )
        return

    await update.message.reply_text("Вот что нашлось ✨", reply_markup=main_keyboard())
    for index, result in enumerate(results, start=1):
        title = result.get("title") or "Без названия"
        summary = result.get("summary") or ""
        text = f"{index}. {title}\n{summary}"
        save = next((item for item in saves if item.get("_save_id") == result["id"]), None)
        file_id = save.get("telegram_file_id") if save else None
        if file_id:
            await update.message.reply_video(video=file_id, caption=text[:1024])
        elif result.get("url"):
            await update.message.reply_text(f"{text}\n\n{result['url']}")
        else:
            await update.message.reply_text(text)


def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("Укажите TELEGRAM_BOT_TOKEN в .env")

    application = Application.builder().token(token).build()
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", start))
    application.add_handler(MessageHandler(filters.VIDEO | filters.Document.VIDEO, handle_video))
    application.add_handler(
        MessageHandler(filters.Regex(f"^({ADD_VIDEO_BUTTON}|{SEARCH_BUTTON})$"), handle_button)
    )
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_query))
    logger.info("Alive Telegram bot запущен")
    application.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
