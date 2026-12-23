
import hashlib
import json
import math
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import yt_dlp
from ollama import chat, ResponseError
from pydantic import BaseModel, Field, ValidationError

from backend.search.embeddings import make_embedding, MODEL_NAME
from backend.storage.saves import (
    instagram_identity,
    load_user_save,
    save_content,
    telegram_identity,
)
from backend.storage.yandex_storage import JsonStore
from backend.processing.adaptive_frames import extract_frames_adaptive


ANALYSIS_SCHEMA_VERSION = 1
ANALYSIS_PIPELINE_VERSION = 1
ANALYSIS_PROMPT_VERSION = 1
ANALYSIS_PROVIDER = "ollama"
QWEN_MODEL = "qwen3-vl:4b-instruct"
WHISPER_MODEL = "mlx-community/whisper-small-mlx"

NUM_PREDICT = 2048
MAX_ATTEMPTS = 2


class ReelAnalysis(BaseModel):
    title: str
    category: str
    summary: str
    tags: list[str] = Field(max_length=12)
    mentioned_items: list[str] = Field(max_length=15)
    key_details: list[str] = Field(max_length=8)
    suggested_action: str | None
    search_text: str


class InvalidAnalysisJSONError(Exception):
    pass


def run_command(command):
    subprocess.run(command, check=True, timeout=120)


def unique_strings(values):
    result = []
    seen = set()

    for value in values:
        if not isinstance(value, str):
            continue

        value = " ".join(value.split())

        if not value:
            continue

        normalized = value.casefold()

        if normalized not in seen:
            seen.add(normalized)
            result.append(value)

    return result


def download_reel(url, temp_dir):
    options = {
        "format": "b[ext=mp4]/b",
        "outtmpl": str(temp_dir / "reel.%(ext)s"),
        "noplaylist": True,
        "socket_timeout": 45,
        "sleep_interval_requests": 1,
    }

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


def get_duration(video_path):
    result = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        text=True,
        timeout=30,
    )

    duration = float(result.strip())

    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Некорректная длительность видео")

    return duration


def transcribe_audio(video_path, temp_dir):
    audio_stream = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=index",
            "-of", "csv=p=0",
            str(video_path),
        ],
        text=True,
    ).strip()

    if not audio_stream:
        return ""

    audio_path = temp_dir / "audio.wav"

    run_command([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", "16000",
        str(audio_path),
    ])

    try:
        import mlx_whisper
    except ImportError:
        print("MLX Whisper не установлен — продолжаем без транскрипции")
        return ""

    result = mlx_whisper.transcribe(
        str(audio_path),
        path_or_hf_repo=WHISPER_MODEL,
    )

    return result["text"].strip()


def analyze_reel(frames, timestamps, metadata, transcript, screen_text):
    description = metadata.get("description") or ""

    if len(frames) <= 6:
        num_ctx = 8192
    else:
        num_ctx = 16384

    messages = [
        {
            "role": "user",
            "content": f"""
Ты анализируешь Instagram Reels для приложения Alive.

Задача — извлечь информацию, по которой
пользователь сможет позже найти сохранённую идею.

Описание автора:
{description}

Распознанная речь:
{transcript}

Текст, обнаруженный на экране (OCR):
{screen_text}

OCR может содержать ошибки распознавания.
Используй его как дополнительный источник информации.
Сверяй названия и детали с кадрами, когда возможно.
Не добавляй неподтверждённые факты.

Временные отметки кадров (в секундах):
{timestamps}

Проанализируй все предоставленные кадры вместе
с описанием автора и распознанной речью.

Верни:
- title: короткое название идеи
- category: основная категория
- summary: содержание ролика
- tags: ключевые слова для поиска
- mentioned_items: конкретные объекты, важные
  для основной идеи ролика и последующего поиска.

  Включай:
  - названия книг, фильмов, заведений, мест и брендов;
  - товары и блюда, которым посвящён ролик;
  - ингредиенты, если ролик содержит рецепт;
  - другие конкретные объекты, непосредственно
    связанные с основной идеей.

  Не включай:
  - случайные предметы на заднем плане;
  - вспомогательный инвентарь, несущественный
    для понимания идеи;
  - повторяющиеся или синонимичные названия.

  Каждый уникальный объект добавляй только один раз,
  независимо от числа его появлений в видео.

  Максимум 15 элементов.
  Если значимых объектов нет, верни пустой массив [].

- key_details: важные факты и инструкции
- suggested_action: конкретное действие, которое
  пользователь может совершить на основе видео.

  Определяй действие исходя из основной идеи ролика,
  даже если автор не формулирует его явно.

  Примеры:
  - Подборка ресторанов → посетить одно из заведений.
  - Рецепт → приготовить блюдо.
  - Подборка книг → прочитать одну из книг.
  - Обзор товара → рассмотреть товар для покупки.
  - Идея путешествия → посетить предложенное место.

  Если видео содержит несколько идей, сформулируй
  одно обобщающее действие.

  Не придумывай конкретные условия или факты,
  которых нет в видео.

  Используй null только в исключительных случаях,
  когда видео не содержит никакой применимой идеи.
- search_text: связное текстовое описание
  для последующего семантического поиска

Обязательно сохраняй конкретные названия и детали.
Если в речи есть ошибки распознавания, используй
кадры для уточнения, когда это возможно.
Не придумывай информацию.
Если факта нет или он неразборчив, не добавляй его.
Пиши на русском языке.

Учитывай, что транскрипция может содержать
слова фоновой музыки, а не речь автора.

Если текст песни не несёт полезной информации
о содержании ролика, игнорируй его.

При извлечении информации:
- Определяй основную идею сохранения.
- Сохраняй конкретные названия, ингредиенты,
  инструкции и другие полезные детали.
- Не включай нерелевантную фоновую музыку.
- Предлагай действие, которое пользователь
  Alive может совершить с сохранённой идеей.


Правила формирования search_text:

- Напиши 2–3 естественных предложения.
- Объясни основную идею видео.
- Опиши, в каких ситуациях сохранёнка
  может быть полезна пользователю.
- Сохраняй важные характеристики,
  влияющие на выбор: место, время,
  бюджет, условия и другие ограничения,
  если они известны.
- Не перечисляй все теги, названия
  и детали подряд.
- Не повторяй title и summary дословно.
- Не добавляй информацию, которой нет
  в видео, и не придумывай характеристики.
- Не используй общие фразы вроде
  «полезное и интересное видео».
- Пиши связным естественным русским языком.
- Пиши от третьего лица в описательном стиле.
- Не обращайся к пользователю напрямую.
- Не используй повелительное наклонение
  («сохраните», «попробуйте», «посетите»).
- Описывай содержание видео и ситуации,
  в которых эта идея может пригодиться.


Ответ должен быть компактным и информативным:

- title: максимум 10 слов.
- category: одна основная категория.
- summary: максимум 3 предложения.
- tags: максимум 12 уникальных ключевых слов.
- mentioned_items: максимум 15 уникальных
  значимых объектов.
- key_details: максимум 8 коротких пунктов.
- suggested_action: одно конкретное действие.
  Используй null, только если действие определить нельзя.
- search_text: 2–3 естественных предложения.

Правила формирования списков:

1. Добавляй только элементы, непосредственно
   связанные с основной идеей видео.
2. Каждый элемент должен содержать новую информацию.
3. Не повторяй элементы дословно или другими словами.
4. Не добавляй элементы ради заполнения списка.
5. Если больше полезной информации нет,
   немедленно завершай массив.
6. Не перечисляй все предметы, присутствующие
   в кадре. Извлекай только значимые для идеи.
7. Не превышай установленное количество элементов.

Критически важно:

- Не повторяй одинаковые фразы, предложения
  или элементы массивов.
- Если объект уже добавлен, не добавляй его повторно,
  даже если он появляется в других кадрах.
- Не продолжай генерацию списка после того,
  как извлечена вся значимая информация.
- Не придумывай дополнительные элементы.
- Не добавляй объяснения вне JSON.
- После заполнения всех полей закрой JSON
  и немедленно заверши ответ.
""",
            "images": [str(path) for path in frames],
        }
    ]

    for attempt in range(MAX_ATTEMPTS):
        current_ctx = num_ctx + 8192 * attempt

        print(f"Контекст Qwen: {current_ctx} токенов")

        try:
            response = chat(
                model=QWEN_MODEL,
                messages=messages,
                format=ReelAnalysis.model_json_schema(),
                options={
                    "temperature": 0,
                    "num_ctx": current_ctx,
                    "num_predict": NUM_PREDICT,
                    "repeat_penalty": 1.2,
                    "repeat_last_n": 512,
                },
            )

        except ResponseError as error:
            context_exceeded = (
                error.status_code == 400
                and "exceeds the available context size" in str(error)
            )

            has_retry = attempt + 1 < MAX_ATTEMPTS

            if context_exceeded and has_retry:
                print("Входные данные не помещаются в контекст.")
                print("Повторяем с увеличенным контекстом...")
                continue

            if metadata.get("private"):
                raise InvalidAnalysisJSONError("Не удалось проанализировать видео.") from None

            output_dir = Path("results")
            output_dir.mkdir(parents=True, exist_ok=True)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            debug_path = output_dir / f"qwen_invalid_{timestamp}.txt"

            debug_path.write_text(
                f"Reels URL: {metadata.get('url', 'Unknown')}\n"
                f"Model: {QWEN_MODEL}\n"
                f"Context: {current_ctx}\n"
                f"Attempt: {attempt + 1}/{MAX_ATTEMPTS}\n"
                f"HTTP status: {error.status_code}\n"
                f"\nOllama error:\n{error}\n",
                encoding="utf-8",
            )

            print(f"Ошибка Ollama. Детали сохранены: {debug_path}")
            raise

        raw_response = response.message.content or ""

        input_tokens = response.prompt_eval_count or 0
        output_tokens = response.eval_count or 0

        print(f"Причина завершения Qwen: {response.done_reason}")
        print(f"Входных токенов: {input_tokens}")
        print(f"Выходных токенов: {output_tokens}")

        try:
            analysis = ReelAnalysis.model_validate_json(raw_response)
            break

        except ValidationError as error:
            context_exhausted = (
                response.done_reason == "length"
                and input_tokens + output_tokens >= current_ctx - 256
                and output_tokens < NUM_PREDICT
            )

            has_retry = attempt + 1 < MAX_ATTEMPTS

            if context_exhausted and has_retry:
                print(
                    "Контекст переполнен. "
                    "Повторяем с увеличенным контекстом..."
                )
                continue

            if metadata.get("private"):
                raise InvalidAnalysisJSONError("Не удалось проанализировать видео.") from None

            output_dir = Path("results")
            output_dir.mkdir(parents=True, exist_ok=True)

            timestamp = datetime.now().strftime(
                "%Y%m%d_%H%M%S_%f"
            )

            debug_path = output_dir / f"qwen_invalid_{timestamp}.txt"

            debug_path.write_text(
                f"Reels URL: {metadata.get('url', 'Unknown')}\n"
                f"Model: {QWEN_MODEL}\n"
                f"Context: {current_ctx}\n"
                f"Done reason: {response.done_reason}\n"
                f"Input tokens: {input_tokens}\n"
                f"Output tokens: {output_tokens}\n"
                f"\nValidation error:\n{error}\n"
                f"\nRaw response:\n{raw_response}\n",
                encoding="utf-8",
            )

            print("Qwen вернула некорректный JSON")
            print(f"Ответ сохранён: {debug_path}")
            print(f"Ошибка валидации: {error}")

            raise InvalidAnalysisJSONError(
                "Qwen не смогла сформировать корректный JSON."
            ) from error

    analysis.tags = unique_strings(analysis.tags)
    analysis.mentioned_items = unique_strings(
        analysis.mentioned_items
    )
    analysis.key_details = unique_strings(
        analysis.key_details
    )

    return analysis


def _analyze_video(video_path, temp_dir, metadata):
    duration = get_duration(video_path)
    frames, timestamps, screen_text = extract_frames_adaptive(video_path, temp_dir, duration)
    transcript = transcribe_audio(video_path, temp_dir)

    start_time = time.perf_counter()
    analysis = analyze_reel(frames, timestamps, metadata, transcript, screen_text)
    qwen_time = time.perf_counter() - start_time
    analysis_data = analysis.model_dump()
    analysis_data["embedding"] = {
        "model": MODEL_NAME,
        "vector": make_embedding(analysis_data["search_text"]),
    }

    return {
        "original_title": metadata["title"],
        "description": metadata["description"],
        "uploader": metadata["uploader"],
        "duration_seconds": duration,
        "transcript": transcript,
        "frame_timestamps": timestamps,
        "analysis": analysis_data,
        "analysis_metadata": {
            "schema_version": ANALYSIS_SCHEMA_VERSION,
            "pipeline_version": ANALYSIS_PIPELINE_VERSION,
            "prompt_version": ANALYSIS_PROMPT_VERSION,
            "provider": ANALYSIS_PROVIDER,
            "model": QWEN_MODEL,
            "analyzed_at": datetime.now(timezone.utc).isoformat(),
        },
        "qwen_time_seconds": round(qwen_time, 2),
    }


def process_reel(url, *, user_id="legacy"):
    content_id, canonical_url = instagram_identity(url)

    def analyze():
        with tempfile.TemporaryDirectory() as directory:
            temp_dir = Path(directory)
            video_path, metadata = download_reel(canonical_url, temp_dir)
            return {
                **_analyze_video(video_path, temp_dir, metadata),
                "canonical_url": canonical_url,
            }

    return save_content(
        JsonStore.from_env(), user_id, content_id, "instagram", url.strip(), analyze,
    )


def find_telegram_save(file_unique_id, *, user_id):
    return load_user_save(JsonStore.from_env(), user_id, telegram_identity(file_unique_id))


def process_uploaded_video(
    video_path, *, user_id, file_id=None, file_unique_id=None, caption="", media_type="video",
):
    source_path = Path(video_path)
    if file_unique_id:
        content_id = telegram_identity(file_unique_id)
    else:
        with source_path.open("rb") as video:
            content_id = "upload_" + hashlib.file_digest(video, "sha256").hexdigest()

    def analyze():
        with tempfile.TemporaryDirectory() as directory:
            temp_dir = Path(directory)
            local_video = temp_dir / f"upload{source_path.suffix.lower() or '.mp4'}"
            shutil.copy2(source_path, local_video)
            return _analyze_video(local_video, temp_dir, {
                "title": None,
                "description": caption,
                "uploader": "Telegram",
                "private": True,
            })

    return save_content(
        JsonStore.from_env(), user_id, content_id, "telegram", None, analyze,
        telegram_file_id=file_id,
        telegram_file_unique_id=file_unique_id,
        telegram_media_type=media_type if file_id else None,
        caption=caption,
    )


if __name__ == "__main__":
    url = input("Вставь ссылку на Reels: ").strip()
    process_reel(url)
