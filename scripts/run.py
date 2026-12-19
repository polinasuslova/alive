import re
import subprocess
from pathlib import Path
from urllib.parse import urlparse

from backend.processing.process_reel import process_reel
from backend.storage.yandex_storage import load_all_saves


def normalize_url(url):
    url = url.strip()
    parsed = urlparse(url)
    host = parsed.netloc.lower().removeprefix("www.")
    parts = [p for p in parsed.path.split("/") if p]

    if (
        host in {"instagram.com", "m.instagram.com"}
        and len(parts) >= 2
        and parts[0] in {"reel", "reels"}
    ):
        return f"instagram:reel:{parts[1]}"

    return url.split("?")[0].rstrip("/")


def read_urls(file_path):
    lines = Path(file_path).read_text(
        encoding="utf-8"
    ).splitlines()

    urls = []

    for line in lines:
        url = line.strip()

        if not url or url.startswith("#"):
            continue

        urls.append(url)

    return urls


def process_batch(urls):
    unique_urls = []
    seen = set()

    for url in urls:
        key = normalize_url(url)

        if key not in seen:
            seen.add(key)
            unique_urls.append(url)

    print("Проверяем сохранёнки на Яндекс Диске...")

    saves = load_all_saves()

    processed = {
        normalize_url(save["url"])
        for save in saves
        if save.get("url")
    }

    successful = 0
    skipped = 0
    failed = []

    total = len(unique_urls)

    for i, url in enumerate(unique_urls, start=1):
        print(f"\n{'=' * 50}")
        print(f"Reels {i}/{total}")
        print(url)
        print("=" * 50)

        if normalize_url(url) in processed:
            print("Уже есть на Яндекс Диске — пропускаем")
            skipped += 1
            continue

        try:
            result = process_reel(url)

            processed.add(normalize_url(url))
            if result.get("url"):
                processed.add(normalize_url(result["url"]))

            successful += 1
            print("Успешно обработано и загружено!")

        except Exception as error:
            print(f"Ошибка: {error}")
            failed.append((url, str(error)))

    print("\n" + "=" * 50)
    print("ИТОГИ ОБРАБОТКИ")
    print(f"Успешно: {successful}")
    print(f"Пропущено: {skipped}")
    print(f"Ошибок: {len(failed)}")

    if failed:
        print("\nНе удалось обработать:")

        for url, error in failed:
            print(f"- {url}")
            print(f"  Причина: {error}")


def main():
    print("Alive — загрузка сохранёнок")
    print("Считываем ссылки из буфера обмена...\n")

    text = subprocess.check_output(
        ["pbpaste"],
        text=True
    )

    urls = [
        url
        for url in re.split(r"[\s,]+", text)
        if url.startswith(("https://", "http://"))
    ]

    if not urls:
        print("В буфере обмена нет ссылок")
        return

    print(f"Найдено ссылок: {len(urls)}")
    process_batch(urls)


if __name__ == "__main__":
    main()