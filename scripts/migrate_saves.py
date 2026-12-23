"""Copy explicitly mapped legacy saves without running video analysis."""

import argparse
import hashlib
import json
from pathlib import Path

from backend.storage.saves import (
    content_lock,
    content_path,
    instagram_identity,
    make_save,
    save_path,
    telegram_identity,
)
from backend.storage.yandex_storage import JsonStore


ANALYSIS_FIELDS = (
    "original_title", "description", "uploader", "duration_seconds",
    "transcript", "frame_timestamps", "analysis", "analysis_metadata", "analysis_metrics", "qwen_time_seconds",
)


def legacy_paths(store, folder):
    for name in store.entries(folder):
        if name.endswith(".json"):
            yield name
    for directory in store.entries(folder, kind="dir"):
        if directory in {"content", "users"} or directory.startswith("."):
            continue
        for name in store.entries(f"{folder}/{directory}"):
            if name.endswith(".json"):
                yield f"{directory}/{name}"


def convert(data, user_id, file_unique_id=None):
    analysis = data.get("analysis")
    if not isinstance(analysis, dict) or not isinstance(analysis.get("embedding"), dict):
        raise ValueError("Отсутствует анализ с embedding")
    url = data.get("url")
    file_id = data.get("telegram_file_id")
    unique = file_unique_id or data.get("telegram_file_unique_id") or data.get("file_unique_id")
    content = {field: data[field] for field in ANALYSIS_FIELDS if field in data}
    metadata = {}
    if unique or file_id or data.get("source") == "telegram" or str(url).startswith("telegram://"):
        source = "telegram"
        if not file_id and isinstance(url, str) and url.startswith("telegram://"):
            file_id = url.removeprefix("telegram://") or None
        if unique:
            content_id = telegram_identity(unique)
        elif file_id:
            content_id = "telegram_legacy_" + hashlib.sha256(file_id.encode()).hexdigest()
        else:
            raise ValueError("Отсутствует идентификатор приватного файла")
        if file_id and file_id.startswith("web_"):
            file_id = None
        metadata = {
            "telegram_file_id": file_id,
            "telegram_file_unique_id": unique,
            "telegram_media_type": data.get("telegram_media_type"),
            "caption": data.get("caption", data.get("description")),
        }
        url = None
    else:
        source = "instagram"
        if not isinstance(url, str):
            raise ValueError("Отсутствует исходный URL")
        content_id, content["canonical_url"] = instagram_identity(url)
    reference = content_path(user_id, content_id, source)
    save = make_save(
        content_id, source, reference, url, saved_at=data.get("saved_at"), **metadata,
    )
    content.update(content_id=content_id, source=source)
    return save_path(user_id, content_id), reference, save, content


def migrate(source, folder, target, owners, *, dry_run, report=print):
    counts = dict(copied=0, planned=0, unmapped=0, existing=0, conflicts=0, errors=0)
    planned = {}
    found = set()

    def copy(path, reference, save, content):
        existing_save = planned.get(path) or target.read(path)
        existing_content = planned.get(reference) or target.read(reference)
        if existing_content is not None and existing_content != content:
            return "conflicts"
        if existing_save is not None:
            reference_matches = all(
                existing_save.get(key) == save[key] for key in ("content_id", "source", "content_path")
            )
            return "existing" if reference_matches and existing_content is not None else "conflicts"
        if dry_run:
            planned.update({path: save, reference: content})
            return "planned"
        if existing_content is None and not target.create(reference, content):
            if target.read(reference) != content:
                return "conflicts"
        if not target.create(path, save):
            return "existing"
        return "copied"

    for name in legacy_paths(source, folder):
        found.add(name)
        if name not in owners:
            counts["unmapped"] += 1
            report(f"unmapped {name}")
            continue
        try:
            mapping = owners[name]
            user_id = mapping["user_id"]
            if not str(user_id).isascii() or not str(user_id).isdecimal():
                raise ValueError("Укажите подтверждённый числовой Telegram ID")
            source_data = source.read(f"{folder}/{name}")
            if not isinstance(source_data, dict):
                raise ValueError("Файл отсутствует или не содержит JSON-объект")
            path, reference, save, content = convert(source_data, user_id, mapping.get("file_unique_id"))
            if dry_run:
                status = copy(path, reference, save, content)
            else:
                with content_lock(target, reference):
                    status = copy(path, reference, save, content)
            counts[status] += 1
            report(f"{status} {name} -> {path}")
        except (ValueError, KeyError, TypeError, OSError) as error:
            counts["errors"] += 1
            report(f"errors {name} ({type(error).__name__})")
    for name in sorted(owners.keys() - found):
        counts["errors"] += 1
        report(f"errors {name} (файл не найден)")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--source-local", type=Path, help="Старый каталог results или его копия")
    source_group.add_argument("--source-yandex", action="store_true", help="Старый каталог app:/saves")
    target_group = parser.add_mutually_exclusive_group(required=True)
    target_group.add_argument("--target-local", type=Path, help="Новый локальный корень, обычно results")
    target_group.add_argument("--target-yandex", action="store_true")
    parser.add_argument("--owners", type=Path, required=True, help="JSON с явно проверенными владельцами")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Только показать план (режим по умолчанию)")
    mode.add_argument("--apply", action="store_true", help="Создать отсутствующие JSON")
    args = parser.parse_args()
    owners = json.loads(args.owners.read_text(encoding="utf-8"))
    if not isinstance(owners, dict):
        parser.error("--owners должен содержать JSON-объект")
    if args.source_yandex or args.target_yandex:
        yandex = JsonStore.from_env()
        if not yandex.token:
            parser.error("Для выбранного режима нужен YANDEX_DISK_TOKEN")
    if args.source_yandex:
        source, folder = yandex, "app:/saves"
    else:
        # The local source is the legacy directory itself, without an app:/ prefix.
        directory = args.source_local.resolve()
        if not directory.is_dir() or directory == directory.parent:
            parser.error("--source-local должен указывать на существующий каталог")
        source, folder = JsonStore(local_root=directory.parent), f"app:/{directory.name}"
    target = yandex if args.target_yandex else JsonStore(local_root=args.target_local)
    print("Режим:", "запись" if args.apply else "dry-run")
    counts = migrate(source, folder, target, owners, dry_run=not args.apply)
    print(json.dumps(counts, ensure_ascii=False))
    return int(bool(counts["conflicts"] or counts["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
