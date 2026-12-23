"""Plan or migrate embeddings in existing JSON without fetching or analyzing video."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from backend.search.embedding_core import GEMINI_MODEL
from backend.search.embedding_service import (
    SearchEmbeddingError, complete_content, experimental_vector, stored_vector,
)
from backend.storage.saves import (
    INSTAGRAM_CONTENT_ID, PRIVATE_CONTENT_ID, content_lock, content_path, user_folder,
)
from backend.storage.yandex_storage import JsonStore


def scoped_records(store, scope, user_id=None, legacy_folder="app:/saves"):
    if scope == "public":
        folder = "app:/content"
        pattern = INSTAGRAM_CONTENT_ID
    elif scope == "private":
        if user_id is None or not re.fullmatch(r"[0-9]+", str(user_id)):
            raise ValueError("Для private укажите подтверждённый числовой --user-id.")
        folder = f"{user_folder(user_id)}/private_content"
        pattern = PRIVATE_CONTENT_ID
    elif scope == "legacy":
        if not re.fullmatch(r"app:/saves(?:/[a-zA-Z0-9_-]+)?", legacy_folder):
            raise ValueError("Для legacy укажите app:/saves или конкретную папку внутри него.")
        folder = legacy_folder
        pattern = r"[\w-]+"
    else:
        raise ValueError("Неизвестная область миграции.")
    for name in sorted(store.entries(folder)):
        if re.fullmatch(pattern + r"\.json", name):
            yield f"{folder}/{name}"


def migrate(store, paths, *, apply=False, backup=None, experiment_cache=None, limit=None):
    if apply and backup is None:
        raise ValueError("Для записи необходим отдельный каталог резервных копий.")
    counts = Counter()
    for path in paths:
        planned = sum(counts[key] for key in ("would_reuse_d", "would_build", "reused_d", "built"))
        if limit is not None and planned >= limit:
            break
        counts["visited"] += 1

        def migrate_one():
            current = store.read(path)
            analysis = current.get("analysis") if isinstance(current, dict) else None
            if not isinstance(analysis, dict) or not isinstance(analysis.get("search_text"), str) or not analysis["search_text"].strip():
                return "skipped"
            if path.startswith("app:/content/") and path != content_path(None, str(current.get("content_id") or ""), "instagram"):
                return "skipped"
            if "/private_content/" in path:
                owner = path.split("/")[2]
                if path != content_path(owner, str(current.get("content_id") or ""), "telegram"):
                    return "skipped"
            if stored_vector(current, GEMINI_MODEL) is not None and not current.get("embedding_pending"):
                return "already_current"
            restored = experimental_vector(experiment_cache, analysis) if experiment_cache else None
            if not apply:
                return "would_reuse_d" if restored is not None else "would_build"

            snapshot = json.dumps(current, sort_keys=True, ensure_ascii=False).encode()
            fingerprint = hashlib.sha256(path.encode() + b"\0" + snapshot).hexdigest()
            backup_path = f"app:/originals/{fingerprint}.json"
            if not backup.create(backup_path, {"source": path, "data": current}):
                if backup.read(backup_path) != {"source": path, "data": current}:
                    raise RuntimeError("Конфликт резервной копии.")
            if path.startswith("app:/content/"):
                scope = "public"
            else:
                scope = (hashlib.sha256(path.encode()).hexdigest() if path.startswith("app:/saves")
                         else f"user-{path.split('/')[2]}")
            updated = complete_content(current, model=GEMINI_MODEL, root=store.local_root, scope=scope, restored=restored)
            original = analysis.get("embedding")
            if isinstance(original, dict) and original.get("model") and original["model"] != GEMINI_MODEL:
                updated["embedding_alternates"] = {**(current.get("embedding_alternates") or {}),
                                                   original["model"]: original}
            store.replace(path, updated)
            return "reused_d" if restored is not None else "built"

        try:
            if apply:
                with content_lock(store, path):
                    status = migrate_one()
            else:
                status = migrate_one()
            counts[status] += 1
        except SearchEmbeddingError:
            counts["embedding_error"] += 1
            break
        except (ValueError, RuntimeError, OSError):
            counts["storage_or_invalid_record"] += 1
            if apply:
                break
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--local-root", type=Path)
    source.add_argument("--yandex", action="store_true")
    parser.add_argument("--scope", required=True, choices=["public", "private", "legacy"])
    parser.add_argument("--user-id")
    parser.add_argument("--legacy-folder", default="app:/saves")
    parser.add_argument("--limit", type=int, help="Ограничить число записей, требующих нового вектора")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    parser.add_argument("--backup-dir", type=Path)
    parser.add_argument("--experiment-cache", type=Path)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit должен быть положительным")
    store = JsonStore.from_env() if args.yandex else JsonStore(local_root=args.local_root.resolve())
    if args.yandex and not store.token:
        parser.error("Для --yandex нужен токен Яндекс Диска")
    backup = None
    if args.apply:
        if args.backup_dir is None:
            parser.error("--apply требует --backup-dir")
        root = args.backup_dir.resolve()
        if root == store.local_root.resolve():
            parser.error("Укажите другой каталог резервных копий")
        backup = JsonStore(local_root=root)
    try:
        paths = scoped_records(store, args.scope, args.user_id, args.legacy_folder)
        counts = migrate(store, paths, apply=args.apply, backup=backup, experiment_cache=args.experiment_cache, limit=args.limit)
    except Exception as error:
        print("Миграция остановлена", type(error).__name__)
        return 1
    print(json.dumps({"mode": "apply" if args.apply else "dry-run", **counts}, ensure_ascii=False))
    return int(bool(counts.get("embedding_error") or counts.get("storage_or_invalid_record")))


if __name__ == "__main__":
    raise SystemExit(main())
