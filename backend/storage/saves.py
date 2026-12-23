"""Content identities, owner-scoped references, and the save transaction."""

import errno
import hashlib
import os
import re
import time
from contextlib import contextmanager
from datetime import date, datetime, timezone
from urllib.parse import urlsplit


def instagram_identity(url: str) -> tuple[str, str]:
    parsed = urlsplit(url.strip())
    path = re.fullmatch(r"/(?:reel|reels|p)/([A-Za-z0-9_-]{1,64})/?", parsed.path)
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.netloc.lower() not in {"instagram.com", "www.instagram.com", "m.instagram.com"}
        or not path
    ):
        raise ValueError("Нужна прямая ссылка на Instagram Reels")
    shortcode = path[1]
    # Hex preserves case-sensitive shortcodes on case-insensitive file systems.
    return f"instagram_{shortcode.encode().hex()}", f"https://www.instagram.com/reel/{shortcode}/"


def telegram_identity(file_unique_id: str) -> str:
    return "telegram_" + hashlib.sha256(file_unique_id.encode()).hexdigest()


def user_folder(user_id: str | int) -> str:
    key = str(user_id)
    if not re.fullmatch(r"(?:[0-9]+|dev|legacy)", key):
        raise ValueError("Ожидается числовой ID пользователя Telegram")
    return f"app:/users/{key}"


INSTAGRAM_CONTENT_ID = r"instagram_(?:[0-9a-f]{2}){1,64}"
PRIVATE_CONTENT_ID = r"(?:telegram|upload|telegram_legacy)_[0-9a-f]{64}"
TRACKER_DEFAULTS = {"status": "saved", "planned_date": None, "completed_date": None}


def save_path(user_id, content_id: str) -> str:
    if not re.fullmatch(f"(?:{INSTAGRAM_CONTENT_ID}|{PRIVATE_CONTENT_ID})", content_id):
        raise ValueError("Некорректный идентификатор сохранения")
    return f"{user_folder(user_id)}/saves/{content_id}.json"


def content_path(user_id, content_id: str, source: str) -> str:
    if source == "instagram" and re.fullmatch(INSTAGRAM_CONTENT_ID, content_id):
        return f"app:/content/{content_id}.json"
    if (
        source == "telegram"
        and re.fullmatch(PRIVATE_CONTENT_ID, content_id)
    ):
        return f"{user_folder(user_id)}/private_content/{content_id}.json"
    raise ValueError("Некорректный идентификатор контента")


@contextmanager
def content_lock(store, reference: str):
    directory = store.local_root / ".locks"
    directory.mkdir(parents=True, exist_ok=True)
    name = hashlib.sha256(reference.encode()).hexdigest()
    # Keep lock files in place so every process locks the same file.
    with (directory / f"{name}.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            while True:
                lock.seek(0)
                try:
                    # Windows permits locking beyond EOF.
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if error.errno != errno.EACCES:
                        raise
                    time.sleep(0.1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def make_save(content_id: str, source: str, reference: str, url: str | None, **metadata):
    return {
        "content_id": content_id,
        "source": source,
        "content_path": reference,
        "url": url,
        **metadata,
    }


def _resolve_save(store, user_id, content_id: str, save: dict) -> dict | None:
    if save.get("content_id") != content_id:
        return None
    try:
        reference = content_path(user_id, content_id, save.get("source"))
    except ValueError:
        return None
    if save.get("content_path") != reference:
        return None
    content = store.read(reference)
    if content is None or content.get("embedding_pending"):
        return None
    if content.get("content_id") != content_id or content.get("source") != save["source"]:
        return None
    return {**content, **save, "analysis": content["analysis"], "_save_id": content_id}


def load_user_save(store, user_id, content_id: str) -> dict | None:
    try:
        path = save_path(user_id, content_id)
    except ValueError:
        return None
    save = store.read(path)
    return _resolve_save(store, user_id, content_id, save) if save is not None else None


def load_user_saves(store, user_id) -> list[dict]:
    saves = []
    for name in store.entries(f"{user_folder(user_id)}/saves"):
        if not name.endswith(".json"):
            continue
        save = load_user_save(store, user_id, name[:-5])
        if save is not None:
            saves.append(save)
    return saves


def save_content(store, user_id, content_id, source, url, analyze, *, complete_analysis=None, **metadata):
    path = save_path(user_id, content_id)
    reference = content_path(user_id, content_id, source)
    with content_lock(store, reference):
        save = store.read(path)
        content = store.read(reference)
        if content is None:
            content = {**analyze(), "content_id": content_id, "source": source}
            if not store.create(reference, content):
                content = store.read(reference)
            if content is None:
                raise RuntimeError("Не удалось прочитать записанный анализ")
        if content.get("content_id") != content_id or content.get("source") != source:
            raise ValueError("Анализ не соответствует сохранению")
        if content.get("embedding_pending"):
            if complete_analysis is None:
                raise RuntimeError("Анализ ожидает embedding")
            completed = complete_analysis(content)
            store.replace(reference, completed)
            content = completed
        analysis = content["analysis"]
        if save is None:
            save = make_save(
                content_id, source, reference, url,
                saved_at=datetime.now(timezone.utc).isoformat(),
                **TRACKER_DEFAULTS,
                **metadata,
            )
            if not store.create(path, save):
                save = store.read(path)
        if save is None or any(
            save.get(key) != value
            for key, value in {"content_id": content_id, "source": source, "content_path": reference}.items()
        ):
            raise ValueError("Некорректная ссылка на анализ")
        return {**content, **save, "analysis": analysis, "_save_id": content_id}


class TrackerValidationError(ValueError):
    pass


def update_tracker(store, user_id, content_id, payload):
    if not isinstance(payload, dict) or set(payload) - {
        "status", "planned_date", "completed_date", "initialize",
    }:
        raise TrackerValidationError("Разрешено изменять только поля трекера")
    status = payload.get("status")
    if status not in ("saved", "planned", "done"):
        raise TrackerValidationError("Некорректный статус")
    initialize = payload.get("initialize", False)
    if type(initialize) is not bool:
        raise TrackerValidationError("Некорректный режим обновления")
    fields = {**TRACKER_DEFAULTS, "status": status}
    date_field = {"planned": "planned_date", "done": "completed_date"}.get(status)
    for field in ("planned_date", "completed_date"):
        value = payload.get(field)
        if field == date_field:
            if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
                raise TrackerValidationError("Укажите дату в формате ГГГГ-ММ-ДД")
            try:
                fields[field] = date.fromisoformat(value).isoformat()
            except ValueError as error:
                raise TrackerValidationError("Некорректная дата") from error
        elif value is not None:
            raise TrackerValidationError("Дата не соответствует статусу")
    try:
        path = save_path(user_id, content_id)
    except ValueError:
        return None
    with content_lock(store, path):
        save = store.read(path)
        if save is None:
            return None
        resolved = _resolve_save(store, user_id, content_id, save)
        if resolved is None:
            return None
        if initialize and any(key in save for key in TRACKER_DEFAULTS):
            return resolved
        if status == "done" and save.get("status") == "done" and save.get("completed_date"):
            return resolved
        updated = {**save, **fields}
        if updated != save:
            store.replace(path, updated)
        return {**resolved, **fields}
