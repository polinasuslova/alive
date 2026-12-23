"""Content identities, owner-scoped references, and the save transaction."""

import errno
import hashlib
import os
import re
import time
from contextlib import contextmanager
from datetime import datetime, timezone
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


def save_path(user_id, content_id: str) -> str:
    return f"{user_folder(user_id)}/saves/{content_id}.json"


def content_path(user_id, content_id: str, source: str) -> str:
    if source == "instagram" and re.fullmatch(r"instagram_[0-9a-f]{2,128}", content_id):
        return f"app:/content/{content_id}.json"
    if (
        source == "telegram"
        and re.fullmatch(r"(?:telegram|upload|telegram_legacy)_[0-9a-f]{64}", content_id)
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
    if content is None:
        return None
    if content.get("content_id") != content_id or content.get("source") != save["source"]:
        return None
    return {**content, **save, "analysis": content["analysis"], "_save_id": content_id}


def load_user_save(store, user_id, content_id: str) -> dict | None:
    save = store.read(save_path(user_id, content_id))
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


def save_content(store, user_id, content_id, source, url, analyze, **metadata):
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
        analysis = content["analysis"]
        if save is None:
            save = make_save(
                content_id, source, reference, url,
                saved_at=datetime.now(timezone.utc).isoformat(),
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
