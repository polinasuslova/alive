"""Telegram entry point for Alive.

Run with: python -m frontend.telegram_bot
"""

import asyncio
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from telegram import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    MenuButtonCommands,
    ReplyKeyboardRemove,
    Update,
    WebAppInfo,
)
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from backend.processing.process_reel import (
    VideoProcessingError, find_telegram_save, process_reel, process_uploaded_video, temporary_video_directory,
)
from backend.storage.saves import instagram_identity


BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")
logging.basicConfig(level=logging.INFO)
# Telegram API request URLs contain the bot token.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


HELP = (
    "Я Alive ✨\n\n"
    "Сохраняю видео и ссылки на Instagram Reels и нахожу нужные идеи по смыслу.\n\n"
    "Отправь видео сюда. В Mini App можно добавить ссылку или найти сохранёнку."
)


def mini_app_keyboard() -> InlineKeyboardMarkup | None:
    url = os.environ.get("MINI_APP_URL", "").strip()
    if not url:
        return None
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("✨ Открыть Alive", web_app=WebAppInfo(url=url))]
    ])


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    cleanup = await update.message.reply_text(
        "...",
        reply_markup=ReplyKeyboardRemove(),
    )
    try:
        await cleanup.delete()
    except Exception:
        logger.debug("Не удалось удалить техническое сообщение")
    await update.message.reply_text(HELP, reply_markup=mini_app_keyboard())


async def handle_video(update: Update, context: ContextTypes.DEFAULT_TYPE):
    message = update.message
    user_id = update.effective_user.id
    media = message.video or message.document
    try:
        existing = await asyncio.to_thread(
            find_telegram_save, media.file_unique_id, user_id=user_id,
        )
        if existing and existing.get("telegram_file_id"):
            file_id = existing["telegram_file_id"]
            if existing.get("telegram_media_type") == "document":
                await message.reply_document(file_id, caption="Видео уже в сохранёнках")
            else:
                await message.reply_video(file_id, caption="Видео уже в сохранёнках")
            return

        with temporary_video_directory() as directory:
            suffix = Path(getattr(media, "file_name", None) or "video.mp4").suffix or ".mp4"
            path = directory / f"video{suffix}"
            status = await message.reply_text("Смотрю ролик и готовлю описание…")
            telegram_file = await context.bot.get_file(media.file_id)
            await telegram_file.download_to_drive(custom_path=path)
            result = await asyncio.to_thread(
                process_uploaded_video,
                path,
                user_id=user_id,
                file_id=media.file_id,
                file_unique_id=media.file_unique_id,
                caption=message.caption or "",
                media_type="video" if message.video else "document",
            )
        await status.edit_text(f"{result['analysis']['title']}\n{result['analysis']['summary']}"[:4096])
    except Exception as error:
        logger.warning("Ошибка обработки Telegram-видео (%s)", type(error).__name__)
        error_text = str(error) if isinstance(error, VideoProcessingError) else "Не получилось обработать видео. Попробуй ещё раз."
        await message.reply_text(error_text)


async def handle_reel(update: Update, context: ContextTypes.DEFAULT_TYPE):
    message = update.message
    url = message.text.strip()
    try:
        instagram_identity(url)
    except ValueError:
        return
    status = await message.reply_text("Смотрю ролик и готовлю описание…")
    try:
        result = await asyncio.to_thread(process_reel, url, user_id=update.effective_user.id)
        await status.edit_text(f"{result['analysis']['title']}\n{result['analysis']['summary']}"[:4096])
    except Exception as error:
        logger.warning("Ошибка обработки Reels (%s)", type(error).__name__)
        error_text = str(error) if isinstance(error, VideoProcessingError) else "Не получилось обработать ролик. Проверь ссылку и попробуй ещё раз."
        await status.edit_text(error_text)


async def reset_menu_button(application: Application) -> None:
    """Leave only the inline Mini App button under the welcome message."""
    await application.bot.set_chat_menu_button(menu_button=MenuButtonCommands())


def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("Укажите TELEGRAM_BOT_TOKEN в .env")
    if not os.environ.get("MINI_APP_URL"):
        raise RuntimeError("Укажите MINI_APP_URL в .env")

    application = (
        Application.builder()
        .token(token)
        .post_init(reset_menu_button)
        .build()
    )
    async def report_error(update: object, context: ContextTypes.DEFAULT_TYPE):
        logger.warning("Ошибка Telegram-бота (%s)", type(context.error).__name__)

    application.add_error_handler(report_error)
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", start))
    private = filters.ChatType.PRIVATE
    application.add_handler(MessageHandler(private & (filters.VIDEO | filters.Document.VIDEO), handle_video))
    application.add_handler(MessageHandler(private & filters.TEXT & ~filters.COMMAND, handle_reel))
    logger.info("Alive Telegram bot запущен")
    application.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
