
import hashlib
import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from pydantic import ValidationError

from backend.search.embeddings import make_embedding, MODEL_NAME
from backend.search.embedding_service import SearchEmbeddingError, complete_content, embedding_identity, selected_model
from backend.storage.saves import (
    instagram_identity,
    load_user_save,
    save_content,
    telegram_identity,
)
from backend.storage.yandex_storage import JsonStore
from backend.processing.analysis_contract import (
    ANALYSIS_PROMPT_VERSION, ANALYSIS_SCHEMA_VERSION, ReelAnalysis, qwen_prompt,
)
from backend.processing.gemini_quota import SharedGeminiQuota
from backend.processing.gemini_video import (
    DEFAULT_MODEL, ExperimentError, GeminiVideoAnalyzer, CallStats, HttpCounter, VideoSettings, create_client,
)
from backend.processing.video_source import QuietDownloader, download_reel, get_duration


ANALYSIS_PIPELINE_VERSION = 1
ANALYSIS_PROVIDER = "ollama"
QWEN_MODEL = "qwen3-vl:4b-instruct"
WHISPER_MODEL = "mlx-community/whisper-small-mlx"

NUM_PREDICT = 2048
MAX_ATTEMPTS = 2
MAX_GEMINI_DURATION = 180
GEMINI_MIME = {".mp4": "video/mp4", ".mov": "video/mov", ".webm": "video/webm"}
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
logger = logging.getLogger(__name__)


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
    from ollama import chat, ResponseError

    description = metadata.get("description") or ""

    if len(frames) <= 6:
        num_ctx = 8192
    else:
        num_ctx = 16384

    messages = [
        {
            "role": "user",
            "content": qwen_prompt(description, transcript, screen_text, timestamps),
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


def extract_frames_adaptive(*args):
    from backend.processing.adaptive_frames import extract_frames_adaptive as extract

    return extract(*args)


def _with_embedding(content, *, store, scope):
    try:
        model = selected_model()
        if model != MODEL_NAME:
            return complete_content(content, model=model, root=store.local_root, scope=scope)
        analysis = content["analysis"]
        vector = make_embedding(analysis["search_text"])
    except SearchEmbeddingError as error:
        raise VideoProcessingError(str(error)) from None
    except Exception:
        raise VideoProcessingError("Не удалось построить поисковый индекс. Повтори сохранение.") from None
    completed = {**content, "analysis": {**analysis, "embedding": {"model": MODEL_NAME, "vector": vector}},
                 "embedding_metadata": {**embedding_identity(MODEL_NAME, analysis),
                                        "embedded_at": datetime.now(timezone.utc).isoformat()}}
    completed.pop("embedding_pending", None)
    return completed


def _analyze_video(video_path, temp_dir, metadata):
    duration = get_duration(video_path)
    frames, timestamps, screen_text = extract_frames_adaptive(video_path, temp_dir, duration)
    transcript = transcribe_audio(video_path, temp_dir)

    start_time = time.perf_counter()
    analysis = analyze_reel(frames, timestamps, metadata, transcript, screen_text)
    qwen_time = time.perf_counter() - start_time
    analysis_data = analysis.model_dump()
    if selected_model() == MODEL_NAME:
        analysis_data["embedding"] = {"model": MODEL_NAME, "vector": make_embedding(analysis_data["search_text"])}
        vector_state = {"embedding_metadata": {**embedding_identity(MODEL_NAME, analysis_data),
                                               "embedded_at": datetime.now(timezone.utc).isoformat()}}
    else:
        vector_state = {"embedding_pending": True}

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
        **vector_state,
    }


class VideoProcessingError(RuntimeError):
    """A message safe to show to the person who submitted the video."""


@contextmanager
def temporary_video_directory():
    directory = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    try:
        yield Path(directory.name)
    finally:
        try:
            directory.cleanup()
            if Path(directory.name).exists():
                logger.warning("Не удалось полностью очистить временные файлы видео")
        except OSError:
            logger.warning("Не удалось очистить временные файлы видео")


def _analyzer():
    load_dotenv(ENV_FILE)
    provider = os.environ.get("ALIVE_VIDEO_ANALYZER", "gemini").strip().lower()
    if provider not in {"gemini", "qwen"}:
        raise VideoProcessingError("Некорректная конфигурация анализатора видео.")
    return provider


def _gemini_error(error):
    reason = error.reason
    if reason in {"quota_or_rate_limit", "local_minute_limit", "local_daily_limit"}:
        return "Лимит Gemini исчерпан. Попробуй позже."
    if reason in {"timeout", "file_processing_timeout", "unavailable"}:
        return "Gemini временно недоступен. Попробуй сохранить видео позже."
    if reason in {"invalid_credentials", "access_denied", "not_found"} and error.operation == "analysis":
        return "Gemini недоступен для этого проекта."
    if error.operation in {"upload", "file_status"}:
        return "Не удалось передать файл в Gemini. Попробуй ещё раз."
    return "Gemini не смог проанализировать видео. Попробуй ещё раз."


def _analyze_with_gemini(video_path, metadata, store, download_seconds):
    started = time.perf_counter()
    try:
        duration = get_duration(video_path, quiet=True)
    except (OSError, ValueError, subprocess.SubprocessError):
        raise VideoProcessingError("Не удалось определить длительность видео.") from None
    if duration > MAX_GEMINI_DURATION:
        raise VideoProcessingError("Ролик длиннее 180 секунд. Отправь более короткое видео.")
    mime = GEMINI_MIME.get(video_path.suffix.lower())
    if not mime:
        raise VideoProcessingError("Этот формат видео Gemini не поддерживает. Используй MP4.")
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise VideoProcessingError("Gemini не настроен: отсутствует API-ключ.")
    counter = HttpCounter()
    try:
        client = create_client(api_key, 120, counter)
    except Exception:
        raise VideoProcessingError("Не удалось запустить клиент Gemini.") from None

    quota = SharedGeminiQuota(store.local_root / ".gemini-quota.sqlite3")
    analyzer = GeminiVideoAnalyzer(client, max_requests=2, retries=1, http_counter=counter, shared_quota=quota)
    media_stats, inference_stats = CallStats(), CallStats()
    settings = VideoSettings(DEFAULT_MODEL)
    try:
        with analyzer.media(video_path, video_path.stat().st_size, duration, mime, media_stats) as (media, transport):
            result = analyzer.analyze(media, metadata["description"], duration, settings, inference_stats)
    except ExperimentError as error:
        logger.warning("Gemini: %s (%s)", error.reason, error.operation)
        raise VideoProcessingError(_gemini_error(error)) from None
    finally:
        if any(error["operation"] == "delete" for error in media_stats.errors):
            logger.warning("Gemini: не удалось удалить временный файл")
        try:
            client.close()
        except Exception:
            logger.warning("Gemini: ошибка закрытия клиента")
    if result["validation"] != "valid":
        raise VideoProcessingError("Gemini вернул неполный или некорректный анализ. Попробуй ещё раз.")
    # The experiment may retain a file handle for cleanup diagnostics. Keep it out of saved metadata.
    media_metrics = media_stats.as_dict()
    media_metrics["errors"] = [
        {key: value for key, value in error.items() if key != "file_name"} for error in media_stats.errors
    ]
    return {
        "original_title": metadata["title"],
        "description": metadata["description"],
        "uploader": metadata["uploader"],
        "duration_seconds": duration,
        "analysis": result["analysis"],
        "analysis_metadata": result["analysis_metadata"],
        "embedding_pending": True,
        "analysis_metrics": {
            "mode": settings.mode, "fps": settings.fps, "resolution": settings.resolution,
            "transport": transport, "download_seconds": download_seconds,
            "total_seconds": time.perf_counter() - started + download_seconds,
            "media_api": media_metrics, "inference_api": inference_stats.as_dict(),
            **{key: result[key] for key in ("usage", "cost", "server_interaction_seconds", "tokens_per_video_second")},
        },
    }


def _store_result(store, user_id, content_id, source, url, analyze, **metadata):
    scope = "public" if source == "instagram" else f"user-{user_id}"

    def finish_embedding(content):
        return _with_embedding(content, store=store, scope=scope)

    try:
        return save_content(
            store, user_id, content_id, source, url, analyze, complete_analysis=finish_embedding, **metadata,
        )
    except (OSError, RuntimeError) as error:
        if isinstance(error, VideoProcessingError) or _analyzer() == "qwen":
            raise
        # HTTP errors and local filesystem errors should never expose signed URLs or secrets.
        raise VideoProcessingError("Не удалось сохранить результат. Повтори сохранение позже.") from None


def process_reel(url, *, user_id="legacy", store=None):
    content_id, canonical_url = instagram_identity(url)
    store = store if store is not None else JsonStore.from_env()

    def analyze():
        provider = _analyzer()
        with temporary_video_directory() as temp_dir:
            started = time.perf_counter()
            if provider == "qwen":
                video_path, metadata = download_reel(canonical_url, temp_dir)
                result = _analyze_video(video_path, temp_dir, metadata)
            else:
                try:
                    video_path, metadata = download_reel(canonical_url, temp_dir, logger=QuietDownloader())
                except Exception:
                    raise VideoProcessingError("Не удалось скачать Reels. Проверь ссылку или повтори позже.") from None
                result = _analyze_with_gemini(video_path, metadata, store, time.perf_counter() - started)
            return {**result, "canonical_url": canonical_url}

    return _store_result(store, user_id, content_id, "instagram", url.strip(), analyze)


def find_telegram_save(file_unique_id, *, user_id):
    return load_user_save(JsonStore.from_env(), user_id, telegram_identity(file_unique_id))


def process_uploaded_video(
    video_path, *, user_id, file_id=None, file_unique_id=None, caption="", media_type="video", store=None,
):
    source_path = Path(video_path)
    store = store if store is not None else JsonStore.from_env()
    if file_unique_id:
        content_id = telegram_identity(file_unique_id)
    else:
        with source_path.open("rb") as video:
            content_id = "upload_" + hashlib.file_digest(video, "sha256").hexdigest()

    def analyze():
        metadata = {"title": None, "description": caption, "uploader": "Telegram", "private": True}
        if _analyzer() == "gemini":
            return _analyze_with_gemini(source_path, metadata, store, 0)
        with temporary_video_directory() as temp_dir:
            local_video = temp_dir / f"upload{source_path.suffix.lower() or '.mp4'}"
            shutil.copy2(source_path, local_video)
            return _analyze_video(local_video, temp_dir, metadata)

    return _store_result(
        store, user_id, content_id, "telegram", None, analyze,
        telegram_file_id=file_id,
        telegram_file_unique_id=file_unique_id,
        telegram_media_type=media_type if file_id else None,
        caption=caption,
    )


if __name__ == "__main__":
    url = input("Вставь ссылку на Reels: ").strip()
    process_reel(url)
