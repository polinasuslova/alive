"""Backend for the Alive Telegram Mini App."""

import hashlib
import hmac
import json
import os
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qsl

from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory

from backend.processing.process_reel import process_reel, process_uploaded_video
from backend.search.search import load_search_data, rerank_candidates, retrieve_candidates


BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="alive-mini-app")
_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()


def _telegram_user() -> dict:
    """Validate Telegram initData and return the user object."""
    init_data = request.headers.get("X-Telegram-Init-Data", "")
    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not init_data or not bot_token:
        if os.environ.get("MINI_APP_DEV_MODE") == "1":
            return {
                "id": "dev",
                "username": os.environ.get("MINI_APP_DEV_USERNAME", "dev_user"),
                "first_name": "Dev",
            }
        raise ValueError("Mini App открыт не из Telegram или не настроен токен бота")

    values = dict(parse_qsl(init_data, keep_blank_values=True))
    received_hash = values.pop("hash", "")
    check_string = "\n".join(f"{key}={value}" for key, value in sorted(values.items()))
    secret_key = hmac.new(b"WebAppData", bot_token.encode(), hashlib.sha256).digest()
    expected_hash = hmac.new(secret_key, check_string.encode(), hashlib.sha256).hexdigest()
    if not received_hash or not hmac.compare_digest(received_hash, expected_hash):
        raise ValueError("Не удалось подтвердить пользователя Telegram")

    try:
        user = json.loads(values.get("user", "{}"))
    except json.JSONDecodeError as error:
        raise ValueError("Некорректные данные пользователя Telegram") from error
    if not user.get("id"):
        raise ValueError("В данных Mini App нет пользователя Telegram")
    return user


def _user_key(user: dict) -> str:
    return str(user["id"])


def _set_job(job_id: str, **values) -> None:
    with _jobs_lock:
        _jobs.setdefault(job_id, {}).update(values)


def _run_processing(job_id: str, *, user_id: str, reel_url: str | None, upload_path: Path | None) -> None:
    try:
        _set_job(job_id, status="processing", message="Смотрю ролик и готовлю описание…")
        if reel_url:
            result = process_reel(reel_url, user_id=user_id)
        else:
            result = process_uploaded_video(upload_path, user_id=user_id)
        analysis = result.get("analysis", {})
        _set_job(job_id, status="done", message="Готово", result={
            "id": result["_save_id"],
            "title": analysis.get("title") or "Без названия",
            "summary": analysis.get("summary") or "",
            "url": result.get("url"),
        })
    except Exception as error:
        if reel_url:
            app.logger.exception("Mini App Reel processing failed")
            message = str(error)
        else:
            app.logger.warning("Mini App video processing failed (%s)", type(error).__name__)
            message = "Не получилось обработать видео"
        _set_job(job_id, status="error", message=message)
    finally:
        if upload_path:
            upload_path.unlink(missing_ok=True)


@app.get("/")
def index():
    return send_from_directory(BASE_DIR / "frontend", "mini_app.html")


@app.get("/api/session")
def session():
    try:
        user = _telegram_user()
    except ValueError as error:
        return jsonify({"error": str(error)}), 401
    return jsonify({"user": user, "user_key": _user_key(user)})


@app.post("/api/process")
def process():
    try:
        user = _telegram_user()
    except ValueError as error:
        return jsonify({"error": str(error)}), 401
    reel_url = (request.form.get("url") or "").strip()
    upload = request.files.get("video")
    if not reel_url and not upload:
        return jsonify({"error": "Пришли видеофайл или ссылку на Instagram Reels"}), 400

    job_id = uuid.uuid4().hex
    upload_path = None
    if upload:
        suffix = Path(upload.filename or "video.mp4").suffix or ".mp4"
        temp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        temp.close()
        upload_path = Path(temp.name)
        upload.save(upload_path)
    _set_job(job_id, status="queued", message="Видео добавлено в очередь", user_id=_user_key(user))
    _executor.submit(_run_processing, job_id, user_id=_user_key(user), reel_url=reel_url or None, upload_path=upload_path)
    return jsonify({"job_id": job_id})


@app.get("/api/jobs/<job_id>")
def job_status(job_id: str):
    try:
        user = _telegram_user()
    except ValueError as error:
        return jsonify({"error": str(error)}), 401
    with _jobs_lock:
        job = dict(_jobs.get(job_id, {}))
    if not job:
        return jsonify({"error": "Задача не найдена"}), 404
    if job.get("user_id") != _user_key(user):
        return jsonify({"error": "Задача не найдена"}), 404
    job.pop("user_id", None)
    return jsonify(job)


@app.post("/api/search")
def search():
    try:
        user = _telegram_user()
    except ValueError as error:
        return jsonify({"error": str(error)}), 401
    query = (request.json or {}).get("query", "").strip()
    if not query:
        return jsonify({"error": "Напиши, что хочешь найти"}), 400
    try:
        saves, matrix = load_search_data(_user_key(user))
        candidates = retrieve_candidates(query, saves, matrix, top_k=10)
        results = rerank_candidates(query, candidates, max_results=3)
    except ValueError:
        return jsonify({"results": [], "message": "Пока нет сохранённых видео"})
    except Exception as error:
        app.logger.warning("Mini App search failed (%s)", type(error).__name__)
        return jsonify({"error": "Не получилось выполнить поиск"}), 500
    return jsonify({"results": [
        {
            "id": item["id"],
            "title": item.get("title") or "Без названия",
            "summary": item.get("summary") or "",
            "url": item.get("url"),
        }
        for item in results
    ]})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("MINI_APP_PORT", "8080")))
