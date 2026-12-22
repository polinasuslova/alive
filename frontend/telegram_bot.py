"""Minimal Telegram launcher for the Alive Mini App.

Run with: python -m frontend.telegram_bot
"""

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
from telegram.ext import Application, CommandHandler, ContextTypes


BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


HELP = (
    "Я Alive ✨\n\n"
    "Сохраняю видео и ссылки на Instagram Reels, кратко описываю их и нахожу нужные идеи по смыслу.\n\n"
    "В Mini App можно добавить видео или найти что-то в своих сохранёнках."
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
        logger.debug("Не удалось удалить техническое сообщение", exc_info=True)
    await update.message.reply_text(HELP, reply_markup=mini_app_keyboard())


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
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", start))
    logger.info("Alive Telegram launcher запущен")
    application.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
