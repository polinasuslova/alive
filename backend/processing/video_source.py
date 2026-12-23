"""Source video download and duration probing shared by the analysis pipelines."""

import math
import subprocess
import time

import yt_dlp


class QuietDownloader:
    def debug(self, _message):
        pass

    warning = error = debug


def download_reel(url, temp_dir, *, logger=None):
    options = {
        "format": "b[ext=mp4]/b",
        "outtmpl": str(temp_dir / "reel.%(ext)s"),
        "noplaylist": True,
        "socket_timeout": 45,
        "sleep_interval_requests": 1,
    }

    if logger is not None:
        options["logger"] = logger

    for attempt in range(2):
        try:
            with yt_dlp.YoutubeDL(options) as ydl:
                info = ydl.extract_info(url, download=True)
            break

        except yt_dlp.utils.DownloadError as error:
            error_text = str(error).lower()

            is_timeout = "timed out" in error_text
            is_empty_response = "empty media response" in error_text

            if not (is_timeout or is_empty_response) or attempt == 1:
                raise

            print("Временная ошибка Instagram.")
            print("Повторяем скачивание через 20 секунд...")
            time.sleep(20)

    video_files = [
        path for path in temp_dir.glob("reel.*")
        if path.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}
    ]

    if not video_files:
        raise FileNotFoundError("Скачанное видео не найдено")

    metadata = {
        "id": info.get("id"),
        "url": info.get("webpage_url") or url,
        "title": info.get("title"),
        "description": info.get("description"),
        "uploader": info.get("uploader"),
    }

    return video_files[0], metadata


def get_duration(video_path, *, quiet=False):
    result = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        text=True,
        timeout=30,
        stderr=subprocess.DEVNULL if quiet else None,
    )

    duration = float(result.strip())

    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Некорректная длительность видео")

    return duration
