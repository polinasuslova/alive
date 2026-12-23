"""Export the top-level test JSON files from app:/saves to a local snapshot."""

import argparse
import json
import logging
import tempfile
from pathlib import Path

from backend.storage.yandex_storage import JsonStore


SOURCE = "app:/saves"
DESTINATION = (
    Path(__file__).resolve().parents[1] / "artifacts" / "embedding_experiments" / "legacy_saves"
)


class ExportError(Exception):
    """A message safe to show in the terminal."""


def export_saves(store: JsonStore, destination: Path) -> int:
    if not store.token:
        raise ExportError("YANDEX_DISK_TOKEN отсутствует в окружении и .env")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Каталог экспорта уже существует")
    names = sorted({name for name in store.entries(SOURCE) if name.lower().endswith(".json")})
    if not names:
        raise ExportError("В app:/saves нет JSON-файлов верхнего уровня")
    if any(
        name != name.strip() or any(char in "/\\:" or ord(char) < 32 for char in name)
        for name in names
    ):
        raise ExportError("Яндекс Диск вернул некорректное имя файла")

    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".export-") as directory:
        snapshot = Path(directory) / "snapshot"
        snapshot.mkdir(mode=0o700)
        for name in names:
            data = store.read(f"{SOURCE}/{name}")
            if not isinstance(data, dict):
                raise ExportError("Один из JSON исчез или не содержит объект")
            with (snapshot / name).open("x", encoding="utf-8") as file:
                json.dump(data, file, ensure_ascii=False, indent=2)
                file.write("\n")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError("Каталог экспорта уже существует")
        snapshot.rename(destination)
    return len(names)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    # HTTP debug logs can contain signed download URLs.
    logging.getLogger("urllib3.connectionpool").setLevel(logging.WARNING)
    try:
        count = export_saves(JsonStore.from_env(), DESTINATION)
    except FileExistsError:
        print("Экспорт остановлен: каталог назначения уже существует или имена файлов конфликтуют.")
        return 1
    except ExportError as error:
        print(str(error))
        return 1
    except Exception as error:
        # Never print provider exceptions, authentication data, or response bodies.
        print(f"Экспорт не завершён ({type(error).__name__}).")
        return 1
    print(f"Экспортировано JSON: {count}")
    print("Каталог: artifacts/embedding_experiments/legacy_saves/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
