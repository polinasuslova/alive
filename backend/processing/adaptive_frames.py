
import math
import re
import subprocess
from difflib import SequenceMatcher

import cv2
import pytesseract


PREVIEW_FPS = 2
PREVIEW_WIDTH = 720
FINAL_WIDTH = 768
MAX_FRAMES = 12
MIN_FRAME_GAP = 0.8


def read_ocr(image):
    try:
        data = pytesseract.image_to_data(
            cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
            lang="rus+eng",
            config="--psm 11",
            output_type=pytesseract.Output.DICT,
        )
    except pytesseract.TesseractNotFoundError:
        # OCR is an enhancement. The video can still be analyzed from
        # frames, metadata and audio when Tesseract is not installed.
        return ""

    words = [
        word.strip()
        for word, conf in zip(
            data["text"], data["conf"]
        )
        if word.strip() and float(conf) >= 40
    ]

    return " ".join(words)


def is_new_text(text, previous):
    if not text or len(re.sub(r"\W", "", text)) < 5:
        return False

    if not previous:
        return True

    similarity = SequenceMatcher(
        None,
        previous.casefold(),
        text.casefold(),
    ).ratio()

    return similarity < 0.8


def color_histogram(image):
    small = cv2.resize(image, (128, 128))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

    hist = cv2.calcHist(
        [hsv], [0, 1], None,
        [16, 16], [0, 180, 0, 256],
    )

    cv2.normalize(hist, hist)
    return hist


def extract_frames_adaptive(
    video_path, temp_dir, duration
):
    preview_dir = temp_dir / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(video_path),
            "-vf",
            f"fps={PREVIEW_FPS},scale={PREVIEW_WIDTH}:-2",
            "-q:v", "5",
            str(preview_dir / "preview_%05d.jpg"),
        ],
        check=True,
        timeout=120,
    )

    preview_files = sorted(
        preview_dir.glob("preview_*.jpg")
    )

    if not preview_files:
        raise RuntimeError(
            "Не удалось извлечь предварительные кадры"
        )

    scanned = []
    text_events = []

    previous_hist = None
    previous_text = ""

    for i, path in enumerate(preview_files):
        frame = cv2.imread(str(path))

        if frame is None:
            continue

        timestamp = min(
            i / PREVIEW_FPS,
            max(0.0, duration - 0.1),
        )

        hist = color_histogram(frame)

        scene_change = (
            cv2.compareHist(
                previous_hist,
                hist,
                cv2.HISTCMP_BHATTACHARYYA,
            )
            if previous_hist is not None
            else 0.0
        )

        text = read_ocr(frame)

        text_changed = is_new_text(
            text, previous_text
        )

        if text_changed:
            text_events.append(
                f"{timestamp:.1f} с: {text}"
            )

        if text:
            previous_text = text

        score = scene_change

        if scene_change >= 0.25:
            score += 2.0

        if text_changed:
            score += 3.0

        scanned.append({
            "time": timestamp,
            "score": score,
        })

        previous_hist = hist

    if not scanned:
        raise RuntimeError(
            "Нет кадров для адаптивного отбора"
        )

    coverage_count = min(
        MAX_FRAMES,
        max(2, math.ceil(duration / 8)),
    )

    chosen = set()

    # Гарантируем покрытие всего видео
    for i in range(coverage_count):
        target = (
            duration * i / max(1, coverage_count - 1)
        )

        nearby = [
            j for j, item in enumerate(scanned)
            if abs(item["time"] - target) <= 1.0
        ]

        if not nearby:
            nearby = list(range(len(scanned)))

        best = max(
            nearby,
            key=lambda j: (
                scanned[j]["score"]
                - 0.15 * abs(
                    scanned[j]["time"] - target
                )
            ),
        )

        chosen.add(best)

    # Добавляем наиболее информативные кадры
    ranked = sorted(
        range(len(scanned)),
        key=lambda j: scanned[j]["score"],
        reverse=True,
    )

    for j in ranked:
        if len(chosen) >= MAX_FRAMES:
            break

        if scanned[j]["score"] < 0.25:
            break

        if all(
            abs(
                scanned[j]["time"]
                - scanned[k]["time"]
            ) >= MIN_FRAME_GAP
            for k in chosen
        ):
            chosen.add(j)

    timestamps = sorted(
        scanned[j]["time"] for j in chosen
    )

    frames_dir = temp_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    frames = []

    # Извлекаем выбранные кадры из оригинала
    for i, timestamp in enumerate(
        timestamps, start=1
    ):
        output_path = (
            frames_dir / f"frame_{i:03d}.jpg"
        )

        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", str(timestamp),
                "-i", str(video_path),
                "-frames:v", "1",
                "-vf", f"scale={FINAL_WIDTH}:-2",
                str(output_path),
            ],
            check=True,
            timeout=30,
        )

        frames.append(output_path)

    screen_text = "\n".join(text_events)

    print(
        f"Предварительно просмотрено: "
        f"{len(scanned)} кадров"
    )
    print(f"Выбрано для Qwen: {len(frames)}")
    print(
        f"Обнаружено изменений текста: "
        f"{len(text_events)}"
    )

    return frames, timestamps, screen_text
