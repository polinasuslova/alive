"""Run Gemini video experiments without starting the Alive services."""

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
import uuid
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv

from backend.processing.gemini_video import (
    API_VERSION, DEFAULT_MODEL, MODEL_LIMITS, TPM, CallStats, ExperimentError, GeminiVideoAnalyzer,
    HttpCounter, VideoSettings, create_client, read_usage, sanitized_error,
)
from backend.processing.video_source import QuietDownloader, download_reel, get_duration
from backend.storage.saves import instagram_identity


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts" / "gemini_experiments"
PRESETS = {
    "A": ("static", 1.0, "low"),
    "B": ("static", 1.0, "high"),
    "C": ("static", 3.0, "low"),
    "D": ("agentic", None, None),
    "E": ("auto", None, None),
}
MIME_TYPES = {".mp4": "video/mp4", ".mov": "video/mov", ".webm": "video/webm"}
STOP_REASONS = {"quota_or_rate_limit", "request_budget_exhausted", "api_call_budget_exhausted",
                "invalid_credentials"}


def resolve_sources(sources):
    """Deduplicate equivalent Reels and local paths within the requested run."""
    resolved = {}
    for value in sources:
        if urlsplit(value).scheme in {"http", "https"}:
            identity, canonical = instagram_identity(value)
            resolved.setdefault(identity, (identity, canonical, value))
        else:
            path = Path(value).expanduser().resolve()
            if path.suffix.lower() != ".mp4" or not path.is_file():
                raise ValueError("Для локального анализа укажите существующий файл MP4")
            resolved.setdefault(path, (None, path, None))
    return list(resolved.values())


def persist(run_dir, report, *, filename):
    output = run_dir / filename
    with output.with_suffix(output.suffix + ".tmp").open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
        file.write("\n")
    output.with_suffix(output.suffix + ".tmp").replace(output)


def empty_result(settings):
    return {
        "settings": asdict(settings),
        "analysis": None,
        "analysis_metadata": None,
        "usage": read_usage(None),
        "server_interaction_seconds": None,
        "tokens_per_video_second": None,
        "cost": {"usd": None, "reason": "no_model_response"},
        "validation": "not_run",
    }


def run_video(engine, source, settings, max_duration):
    identity, location, original_url = source
    shared = {
        "video_id": identity, "source_url": original_url, "duration_seconds": None, "source_bytes": None,
        "transport": None, "download_seconds": 0.0, "upload_seconds": None, "media_total_seconds": 0.0,
    }
    started = engine.clock()
    stats = CallStats()
    rows = []
    halted = None
    with tempfile.TemporaryDirectory(prefix="alive-gemini-") as directory:
        try:
            if original_url is not None:
                download_started = engine.clock()
                try:
                    path, metadata = download_reel(location, Path(directory), logger=QuietDownloader())
                    description = metadata.get("description")
                except Exception:
                    raise ExperimentError("video_download_failed", "download") from None
                finally:
                    shared["download_seconds"] = engine.clock() - download_started
            else:
                path, description = location, None
                with path.open("rb") as file:
                    shared["video_id"] = "sha256_" + hashlib.file_digest(file, "sha256").hexdigest()
            shared["source_bytes"] = path.stat().st_size
            try:
                duration = get_duration(path, quiet=True)
            except Exception:
                raise ExperimentError("video_duration_unavailable", "source") from None
            shared["duration_seconds"] = duration
            if duration > max_duration:
                raise ExperimentError("video_exceeds_duration_limit", "source")
            if path.suffix.lower() not in MIME_TYPES:
                raise ExperimentError("unsupported_video_format", "source")
            mime_type = MIME_TYPES[path.suffix.lower()]
            use_files = len(settings) > 1 or any(setting.mode != "static" for setting in settings)
            with engine.media(
                path, shared["source_bytes"], duration, mime_type, stats, use_files=use_files,
            ) as (media, transport):
                shared["transport"] = transport
                for setting in settings:
                    attempt_started = engine.clock()
                    attempt = CallStats()
                    result = empty_result(setting)
                    try:
                        result.update(engine.analyze(media, description, duration, setting, attempt))
                    except Exception as error:
                        error = sanitized_error(error, "analysis")
                        attempt.errors.append(error.as_dict())
                        if error.reason in STOP_REASONS:
                            halted = error.reason
                    rows.append({
                        **result, **attempt.as_dict(),
                        "analysis_seconds": attempt.seconds["analysis"],
                        "variant_seconds": engine.clock() - attempt_started,
                    })
                    if halted:
                        break
        except KeyboardInterrupt:
            halted = "interrupted"
            stats.errors.append(ExperimentError("interrupted", "run").as_dict())
        except Exception as error:
            error = sanitized_error(error, "source")
            stats.errors.append(error.as_dict())
            if error.reason in STOP_REASONS:
                halted = error.reason
        finally:
            shared["upload_seconds"] = stats.seconds.get("upload")
            shared["total_seconds"] = engine.clock() - started
            shared["media_total_seconds"] = max(0.0, shared["total_seconds"] - sum(row["variant_seconds"] for row in rows))
            shared.update(stats.as_dict())

    if not rows:
        rows = [{
            **empty_result(setting), **CallStats().as_dict(),
            "analysis_seconds": 0.0, "variant_seconds": 0.0,
        } for setting in settings]
    return shared, rows, halted


CSV_FIELDS = (
    "result_file", "video_id", "source_url", "duration_seconds", "source_bytes", "transport",
    "requested_model", "actual_model", "mode", "fps", "resolution", "validation",
    "download_seconds", "upload_seconds", "analysis_seconds", "server_interaction_seconds", "variant_seconds", "total_seconds",
    "input_tokens", "output_tokens", "thinking_tokens", "tool_use_tokens", "cached_tokens",
    "total_tokens", "tokens_per_video_second", "api_calls", "http_requests", "retries",
    "estimated_usd", "cost_reason", "errors",
)


def summary_row(filename, row, media):
    return {
        "result_file": filename,
        **{key: media[key] for key in ("video_id", "source_url", "duration_seconds", "source_bytes", "transport")},
        **{key: row[key] for key in (
            "analysis_seconds", "server_interaction_seconds", "variant_seconds", "validation", "tokens_per_video_second",
        )},
        **{key: row["settings"][key] for key in ("mode", "fps", "resolution")},
        **{f"{kind}_tokens": row["usage"][kind] for kind in ("input", "output", "thinking", "tool_use", "cached", "total")},
        "requested_model": row["settings"]["model"],
        "actual_model": (row["analysis_metadata"] or {}).get("model"),
        "download_seconds": media["download_seconds"],
        "upload_seconds": media["upload_seconds"],
        "total_seconds": row["variant_seconds"] + media["media_total_seconds"],
        "api_calls": row["api_calls"] + media["api_calls"],
        "http_requests": (
            (row["http_requests"] or 0) + (media["http_requests"] or 0)
            if row["http_requests"] is not None or media["http_requests"] is not None else None
        ),
        "retries": row["retries"] + media["retries"],
        "estimated_usd": row["cost"]["usd"],
        "cost_reason": row["cost"]["reason"],
        "errors": "; ".join(item["reason"] for item in media["errors"] + row["errors"]),
    }


def run(engine, sources, settings, max_duration, root=ARTIFACTS):
    utc = datetime.now(timezone.utc)
    run_dir = root / f"{utc:%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, mode=0o700)
    started = engine.clock()
    stopped = None
    failed = False
    written = 0
    with (run_dir / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        try:
            for index, source in enumerate(sources, start=1):
                if engine.generation_calls >= engine.max_requests:
                    stopped = "request_budget_exhausted"
                    break
                media, results, stopped = run_video(engine, source, settings, max_duration)
                media_file = f"video-{index:03d}.json"
                persist(run_dir, media, filename=media_file)
                for variant, row in enumerate(results, start=1):
                    filename = f"video-{index:03d}-case-{variant:02d}.json"
                    metrics = summary_row(filename, row, media)
                    persist(run_dir, {**row, "video": media_file, "metrics": metrics}, filename=filename)
                    writer.writerow(metrics)
                    written += 1
                    failed |= row["validation"] != "valid"
                if any(item["operation"] == "delete" for item in media["errors"]):
                    stopped = stopped or "file_cleanup_failed"
                file.flush()
                if stopped:
                    break
        except KeyboardInterrupt:
            stopped = "interrupted"
            failed = True
        finally:
            persist(run_dir, {
                "started_at": utc.isoformat(),
                "api": "interactions",
                "api_version": API_VERSION,
                "max_duration_seconds": max_duration,
                "settings": [asdict(setting) for setting in settings],
                "source_count": len(sources),
                "cases_written": written,
                "api_calls": engine.api_calls,
                "generation_calls": engine.generation_calls,
                "http_requests": engine.http_counter.requests if engine.http_counter else None,
                "total_seconds": engine.clock() - started,
                "stopped": stopped,
            }, filename="run.json")
    return run_dir, 1 if failed or stopped else 0


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Укажите положительное число")
    return number


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Укажите положительное целое число")
    return number


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    models = commands.add_parser("models", help="Проверить ключ через список моделей без анализа видео")
    models.add_argument("--timeout", type=positive_float, default=120)
    analyze = commands.add_parser("analyze", help="Анализ, пакет или сравнение")
    analyze.add_argument("sources", nargs="*", help="Путь к MP4 или прямая ссылка Instagram")
    analyze.add_argument("--list", type=Path, help="UTF-8; один путь или URL на строку")
    analyze.add_argument("--model", action="append", choices=MODEL_LIMITS)
    analyze.add_argument("--preset", action="append", choices=PRESETS)
    analyze.add_argument("--mode", choices=("static", "agentic", "auto"))
    analyze.add_argument("--fps", type=float, choices=(1.0, 2.0, 3.0))
    analyze.add_argument("--resolution", choices=("low", "high"))
    analyze.add_argument("--max-duration", type=positive_float, default=180)
    analyze.add_argument("--max-requests", type=positive_int, help="Лимит анализов, включая повторные попытки")
    analyze.add_argument("--max-api-calls", type=positive_int, default=60, help="Лимит вызовов SDK, включая Files API")
    analyze.add_argument("--rpm", type=positive_int, help="Пониженный лимит запросов в минуту для каждой модели")
    analyze.add_argument("--rpd", type=positive_int, help="Пониженный лимит запросов на модель за запуск")
    analyze.add_argument("--tpm", type=positive_int, default=TPM)
    analyze.add_argument("--retries", type=int, choices=(0, 1, 2), default=1)
    analyze.add_argument("--timeout", type=positive_float, default=120)
    analyze.add_argument("--file-wait", type=positive_float, default=100)
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()
    settings = sources = None
    if args.command == "analyze":
        try:
            raw_sources = list(args.sources)
            if args.list:
                raw_sources.extend(
                    line.strip() for line in args.list.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.lstrip().startswith("#")
                )
            sources = resolve_sources(raw_sources)
            if not sources:
                raise ValueError("Укажите хотя бы один источник")
            if args.preset and any(value is not None for value in (args.mode, args.fps, args.resolution)):
                raise ValueError("Используйте либо --preset, либо --mode/--fps/--resolution")
            variants = (
                [PRESETS[preset] for preset in dict.fromkeys(args.preset)]
                if args.preset else [(args.mode or "static", args.fps, args.resolution)]
            )
            settings = [
                VideoSettings(model, *variant)
                for model in dict.fromkeys(args.model or [DEFAULT_MODEL])
                for variant in variants
            ]
            counts = Counter(setting.model for setting in settings)
            for model, count in counts.items():
                if count * len(sources) > min(args.rpd or MODEL_LIMITS[model][1], MODEL_LIMITS[model][1]):
                    raise ValueError("План превышает лимит запросов на модель")
            planned = len(sources) * len(settings)
            if (args.list or planned > 1) and args.max_requests is None:
                raise ValueError("Для пакетного запуска или сравнения явно укажите --max-requests")
            if planned > (args.max_requests or 1) or planned > args.max_api_calls:
                raise ValueError("План превышает лимит запросов")
            if args.tpm > TPM:
                raise ValueError(f"--tpm не может превышать {TPM}")
        except (OSError, ValueError) as error:
            parser.error(str(error) if type(error) is ValueError else "Не удалось прочитать список источников")

    load_dotenv(ROOT / ".env")
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        parser.error("GEMINI_API_KEY отсутствует в окружении и .env")
    counter = HttpCounter()
    try:
        client = create_client(api_key, args.timeout, counter)
    except ImportError:
        parser.error("Установите зависимости из requirements-gemini.txt")
    except Exception:
        parser.error("Не удалось создать клиент Gemini")
    try:
        if args.command == "models":
            try:
                for model in client.models.list(config={"page_size": 100}):
                    if model.name:
                        print(model.name)
            except Exception as error:
                safe = sanitized_error(error, "models")
                print(f"Не удалось получить список моделей ({safe.reason}, HTTP {safe.status or '—'})")
                return 1
            print(f"Список моделей получен. HTTP-запросов: {counter.requests}")
            return 0
        experiment = GeminiVideoAnalyzer(
            client, max_requests=args.max_requests or 1, max_api_calls=args.max_api_calls,
            retries=args.retries, rpm=args.rpm, tpm=args.tpm, rpd=args.rpd, file_wait=args.file_wait,
            http_counter=counter,
        )
        output, status = run(experiment, sources, settings, args.max_duration)
        print(f"Результаты: {output.relative_to(ROOT)}")
        if status:
            report = json.loads((output / "run.json").read_text(encoding="utf-8"))
            with (output / "summary.csv").open(encoding="utf-8", newline="") as file:
                reasons = {
                    reason for row in csv.DictReader(file) for reason in row["errors"].split("; ") if reason
                }
            if report["stopped"]:
                reasons.add(report["stopped"])
            if "video_exceeds_duration_limit" in reasons:
                print(f"Ролик превышает лимит {args.max_duration:g} с. Анализ не запускался для этого ролика.")
            if reasons:
                print("Статус запуска:", ", ".join(sorted(reasons)))
        return status
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
