"""Telegram entry point for Alive.

Run with: python -m frontend.telegram_bot
"""

import asyncio
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from telegram import (
    BotCommand,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    MenuButtonWebApp,
    ReplyKeyboardRemove,
    Update,
    WebAppInfo,
)
from telegram.constants import ChatType, ParseMode
from telegram.error import TelegramError
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, ContextTypes, MessageHandler, filters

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


WELCOME = (
    "<b>Привет! Я Alive 💜</b>\n\n"
    "Помогаю превращать сохранённые идеи в реальные действия.\n\n"
    "Просто отправь мне ссылку на Reels или видео — я проанализирую его и добавлю в твою библиотеку.\n\n"
    "В приложении ты сможешь находить идеи, подбирать их под настроение и отмечать реализованные."
)
OPEN_ALIVE = "Открыть Alive"
RESTART_BOT = "Перезапустить бота"
RESTART_CALLBACK = "alive:restart"


def mini_app_info() -> WebAppInfo:
    return WebAppInfo(url=os.environ["MINI_APP_URL"].strip())


def mini_app_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [InlineKeyboardButton(OPEN_ALIVE, web_app=mini_app_info())],
        [InlineKeyboardButton(RESTART_BOT, callback_data=RESTART_CALLBACK)],
    ])


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat = update.effective_chat
    if chat is None:
        return
    private = chat.type == ChatType.PRIVATE
    if private:
        # Telegram accepts one markup per message. Clear the old keyboard separately.
        try:
            cleanup = await context.bot.send_message(chat.id, "…", reply_markup=ReplyKeyboardRemove())
            await cleanup.delete()
        except TelegramError:
            logger.debug("Не удалось убрать старую клавиатуру или техническое сообщение")
    await context.bot.send_message(
        chat.id, WELCOME, parse_mode=ParseMode.HTML, reply_markup=mini_app_keyboard() if private else None,
    )


async def restart(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.callback_query.answer()
    if update.effective_chat and update.effective_chat.type == ChatType.PRIVATE:
        await start(update, context)


def save_confirmation(result):
    analysis = result["analysis"]
    return f"Сохранено в библиотеку 💜\n\n{analysis['title']}\n{analysis['summary']}"[:4096]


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
        await status.edit_text(save_confirmation(result))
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
        await status.edit_text(save_confirmation(result))
    except Exception as error:
        logger.warning("Ошибка обработки Reels (%s)", type(error).__name__)
        error_text = str(error) if isinstance(error, VideoProcessingError) else "Не получилось обработать ролик. Проверь ссылку и попробуй ещё раз."
        await status.edit_text(error_text)


async def configure_bot(application: Application) -> None:
    await application.bot.set_chat_menu_button(menu_button=MenuButtonWebApp(text=OPEN_ALIVE, web_app=mini_app_info()))
    await application.bot.set_my_commands([BotCommand("start", RESTART_BOT)])


def build_application(token: str) -> Application:
    application = (
        Application.builder()
        .token(token)
        .post_init(configure_bot)
        .build()
    )

    async def report_error(update: object, context: ContextTypes.DEFAULT_TYPE):
        logger.warning("Ошибка Telegram-бота (%s)", type(context.error).__name__)

    application.add_error_handler(report_error)
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", start))
    application.add_handler(CallbackQueryHandler(restart, pattern=rf"\A{RESTART_CALLBACK}\Z"))
    private = filters.ChatType.PRIVATE
    application.add_handler(MessageHandler(private & (filters.VIDEO | filters.Document.VIDEO), handle_video))
    application.add_handler(MessageHandler(private & filters.TEXT & ~filters.COMMAND, handle_reel))
    return application


def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("Укажите TELEGRAM_BOT_TOKEN в .env")
    if not os.environ.get("MINI_APP_URL", "").strip():
        raise RuntimeError("Укажите MINI_APP_URL в .env")
    application = build_application(token)
    logger.info("Alive Telegram bot запущен")
    application.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
