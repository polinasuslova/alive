"""Backend for the Alive Telegram Mini App."""

import hashlib
import hmac
import json
import logging
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, wraps
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory

from backend.processing.process_reel import VideoProcessingError, process_reel
from backend.search.embedding_service import SearchEmbeddingError, selected_model
from backend.search.search import build_index, rank_search_results, retrieve_candidates
from backend.storage.saves import (
    TRACKER_DEFAULTS, TrackerValidationError, instagram_identity, load_user_save,
    load_user_saves, update_tracker,
)
from backend.storage.yandex_storage import JsonStore


BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")
app = Flask(__name__, static_folder="static", static_url_path="/assets")
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
# Request URLs for bot delivery and presigned storage links are sensitive.
logging.getLogger("urllib3.connectionpool").setLevel(logging.WARNING)
INIT_DATA_MAX_AGE = 24 * 60 * 60
INIT_DATA_CLOCK_SKEW = 60
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="alive-mini-app")
_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()


def _telegram_user() -> dict:
    """Validate Telegram initData and return the user object."""
    init_data = request.headers.get("X-Telegram-Init-Data", "")
    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not init_data:
        if (
            os.environ.get("MINI_APP_DEV_MODE") == "1"
            and request.remote_addr in {"127.0.0.1", "::1"}
            and urlsplit(request.host_url).hostname in {"localhost", "127.0.0.1", "::1"}
            and not any(header in request.headers for header in ("Forwarded", "X-Forwarded-For", "X-Forwarded-Host"))
        ):
            return {
                "id": "dev",
                "username": os.environ.get("MINI_APP_DEV_USERNAME", "dev_user"),
                "first_name": "Dev",
            }
        raise ValueError("Открой Alive из Telegram")
    if not bot_token:
        raise ValueError("Авторизация Telegram недоступна")

    pairs = parse_qsl(init_data, keep_blank_values=True, strict_parsing=True, max_num_fields=32)
    values = dict(pairs)
    if len(values) != len(pairs) or any(
        not re.fullmatch(r"[a-zA-Z0-9_]+", key) or "\n" in value or "\r" in value
        for key, value in pairs
    ):
        raise ValueError("Некорректные данные Telegram")
    received_hash = values.pop("hash", "")
    check_string = "\n".join(f"{key}={value}" for key, value in sorted(values.items()))
    secret_key = hmac.new(b"WebAppData", bot_token.encode(), hashlib.sha256).digest()
    expected_hash = hmac.new(secret_key, check_string.encode(), hashlib.sha256).hexdigest()
    if not re.fullmatch(r"[a-f0-9]{64}", received_hash) or not hmac.compare_digest(received_hash, expected_hash):
        raise ValueError("Не удалось подтвердить пользователя Telegram")

    auth_date = values.get("auth_date", "")
    if not re.fullmatch(r"[0-9]{1,12}", auth_date):
        raise ValueError("Некорректные данные Telegram")
    age = time.time() - int(auth_date)
    if not -INIT_DATA_CLOCK_SKEW <= age <= INIT_DATA_MAX_AGE:
        raise ValueError("Сессия истекла. Открой Alive заново из Telegram")

    user = json.loads(values.get("user", "{}"))
    user_id = user.get("id") if isinstance(user, dict) else None
    if type(user_id) is not int or not 0 < user_id < 2**52:
        raise ValueError("Некорректный ID пользователя Telegram")
    return user


def _user_key(user: dict) -> str:
    return str(user["id"])


def telegram_required(view):
    @wraps(view)
    def authenticated(*args, **kwargs):
        try:
            user = _telegram_user()
        except (ValueError, RecursionError):
            return jsonify({"error": "Не удалось подтвердить сессию. Открой Alive из Telegram"}), 401
        return view(user, *args, **kwargs)
    return authenticated


@app.after_request
def prevent_api_caching(response):
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


def _set_job(job_id: str, **values) -> None:
    with _jobs_lock:
        _jobs.setdefault(job_id, {}).update(values)


def _public_original(save):
    url = save.get("url")
    if save.get("source") == "instagram" and isinstance(url, str):
        try:
            if instagram_identity(url)[0] == save["_save_id"]:
                return url
        except ValueError:
            pass
    return None


def _telegram_file_id(save):
    file_id = save.get("telegram_file_id")
    if save.get("source") == "telegram" and isinstance(file_id, str):
        if file_id and not file_id.startswith("web_"):
            return file_id
    return None


def _save_view(save):
    analysis = save["analysis"]
    url = _public_original(save)
    return {
        "id": save["_save_id"],
        "title": analysis.get("title") or "Без названия",
        "summary": analysis.get("summary") or "",
        "url": url,
        "original": "link" if url else "telegram" if _telegram_file_id(save) else "unavailable",
        "saved_at": save.get("saved_at"),
        "tracker_initialized": any(key in save for key in TRACKER_DEFAULTS),
        **{key: save.get(key, default) for key, default in TRACKER_DEFAULTS.items()},
    }


def _run_processing(job_id: str, *, user_id: str, reel_url: str) -> None:
    try:
        _set_job(job_id, status="processing", message="Смотрю ролик и готовлю описание…")
        result = process_reel(reel_url, user_id=user_id)
        _set_job(job_id, status="done", message="Готово", result=_save_view(result))
    except Exception as error:
        app.logger.warning("Mini App Reel processing failed (%s)", type(error).__name__)
        message = str(error) if isinstance(error, VideoProcessingError) else "Не получилось обработать ролик. Проверь ссылку."
        _set_job(job_id, status="error", message=message)


@app.get("/")
def index():
    return send_from_directory(BASE_DIR / "frontend", "mini_app.html")


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/api/session")
@telegram_required
def session(user):
    return jsonify({"user": user, "user_key": _user_key(user)})


@lru_cache(maxsize=1)
def _bot_chat_url(token):
    response = requests.get(f"https://api.telegram.org/bot{token}/getMe", timeout=4, allow_redirects=False)
    if response.status_code != 200:
        raise ValueError("Telegram did not provide bot details")
    data = response.json()
    result = data.get("result") if isinstance(data, dict) and data.get("ok") is True else None
    username = result.get("username") if isinstance(result, dict) and result.get("is_bot") is True else None
    if not isinstance(username, str) or not re.fullmatch(r"[a-zA-Z0-9_]{5,32}", username):
        raise ValueError("Telegram returned an invalid bot username")
    return f"https://t.me/{username}"


@app.get("/api/bot-link")
@telegram_required
def bot_link(user):
    try:
        token = os.environ.get("TELEGRAM_BOT_TOKEN")
        if not token:
            raise ValueError("Bot token is missing")
        url = _bot_chat_url(token)
    except (requests.RequestException, ValueError):
        return jsonify({"error": "Не удалось открыть чат с ботом. Попробуй ещё раз."}), 503
    return jsonify({"url": url})


@app.post("/api/process")
@telegram_required
def process(user):
    if request.files or "video" in request.form:
        return jsonify({"error": "Отправь видеофайл боту Alive в личном чате"}), 400
    reel_url = (request.form.get("url") or "").strip()
    try:
        instagram_identity(reel_url)
    except ValueError:
        return jsonify({"error": "Вставь прямую ссылку на Instagram Reels"}), 400
    job_id = uuid.uuid4().hex
    user_id = _user_key(user)
    _set_job(job_id, status="queued", message="Видео добавлено в очередь", user_id=user_id)
    _executor.submit(_run_processing, job_id, user_id=user_id, reel_url=reel_url)
    return jsonify({"job_id": job_id})


@app.get("/api/jobs/<job_id>")
@telegram_required
def job_status(user, job_id: str):
    with _jobs_lock:
        job = dict(_jobs.get(job_id, {}))
    if job.get("user_id") != _user_key(user):
        return jsonify({"error": "Задача не найдена"}), 404
    job.pop("user_id")
    return jsonify(job)


@app.get("/api/saves")
@telegram_required
def saves(user):
    try:
        saved = load_user_saves(JsonStore.from_env(), _user_key(user))
        views = sorted((_save_view(save) for save in saved), key=lambda item: item["saved_at"] or "", reverse=True)
    except Exception as error:
        app.logger.warning("Mini App save list failed (%s)", type(error).__name__)
        return jsonify({"error": "Не удалось загрузить сохранёнки"}), 503
    return jsonify({"saves": views})


@app.patch("/api/saves/<content_id>")
@telegram_required
def patch_save(user, content_id):
    try:
        save = update_tracker(JsonStore.from_env(), _user_key(user), content_id, request.get_json(silent=True))
    except TrackerValidationError:
        return jsonify({"error": "Проверь статус и дату"}), 400
    except Exception as error:
        app.logger.warning("Mini App tracker update failed (%s)", type(error).__name__)
        return jsonify({"error": "Не удалось сохранить изменения. Попробуй ещё раз."}), 503
    if save is None:
        return jsonify({"error": "Сохранёнка не найдена"}), 404
    return jsonify(_save_view(save))


def _send_original(user_id, file_id, media_type):
    field = "document" if media_type == "document" else "video"
    method = "sendDocument" if field == "document" else "sendVideo"
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    response = requests.post(
        f"https://api.telegram.org/bot{token}/{method}",
        json={"chat_id": int(user_id), field: file_id},
        timeout=20,
        allow_redirects=False,
    )
    if response.status_code != 200 or not response.json().get("ok"):
        raise RuntimeError("Telegram did not deliver the original")


@app.post("/api/saves/<content_id>/original")
@telegram_required
def original(user, content_id):
    user_id = _user_key(user)
    try:
        save = load_user_save(JsonStore.from_env(), user_id, content_id)
    except Exception as error:
        app.logger.warning("Mini App original lookup failed (%s)", type(error).__name__)
        return jsonify({"error": "Не удалось загрузить сохранёнку"}), 503
    if save is None:
        return jsonify({"error": "Сохранёнка не найдена"}), 404
    url = _public_original(save)
    if url:
        return jsonify({"url": url})
    file_id = _telegram_file_id(save)
    if not file_id or user_id == "dev":
        return jsonify({"error": "Оригинал видео недоступен"}), 404
    try:
        _send_original(user_id, file_id, save.get("telegram_media_type"))
    except Exception as error:
        app.logger.warning("Mini App Telegram delivery failed (%s)", type(error).__name__)
        return jsonify({"error": "Не удалось отправить видео. Проверь личный чат с ботом."}), 502
    return jsonify({"sent": True})


@app.post("/api/search")
@telegram_required
def search(user):
    payload = request.get_json(silent=True)
    query = payload.get("query") if isinstance(payload, dict) else None
    if not isinstance(query, str) or not query.strip():
        return jsonify({"error": "Напиши, что хочешь найти"}), 400
    query = query.strip()
    if len(query) > 4000:
        return jsonify({"error": "Сократи запрос до 4000 символов"}), 400
    try:
        store = JsonStore.from_env()
        user_id = _user_key(user)
        saves = load_user_saves(store, user_id)
        model = selected_model()
        try:
            indexed_saves, matrix = build_index(saves, model=model)
        except ValueError:
            return jsonify({"results": [], "search_mode": "empty_library", "message": "Пока нет сохранённых видео"})
        candidates = retrieve_candidates(
            query, indexed_saves, matrix, top_k=10, model=model, root=store.local_root, user_id=user_id,
        )
        results, notice = rank_search_results(query, candidates, root=store.local_root, user_id=user_id)
    except SearchEmbeddingError as error:
        return jsonify({"error": str(error)}), 503
    except Exception as error:
        app.logger.warning("Mini App search failed (%s)", type(error).__name__)
        return jsonify({"error": "Не получилось выполнить поиск"}), 500
    by_id = {save["_save_id"]: save for save in indexed_saves}
    return jsonify({
        "results": [_save_view(by_id[item["id"]]) for item in results],
        "search_mode": "simplified" if notice else "reranked",
        **({"message": notice} if notice else {}),
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("MINI_APP_PORT", "8080")))
