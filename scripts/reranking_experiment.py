"""Compare reranking strategies using the saved configuration D rankings."""

import argparse
import asyncio
import time
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from contextlib import ExitStack
from collections import Counter

from dotenv import load_dotenv

from backend.processing.gemini_video import ExperimentError, HttpCounter, create_client
from backend.search.embedding_experiment import query_metrics
from backend.processing.gemini_quota import SharedGeminiQuota
from backend.storage.yandex_storage import LOCAL_RESULTS_DIR
from backend.search import flash_lite_reranker as flash
from backend.search.gemma_reranker import (
    MODEL, PROMPT_VERSION, GemmaReranker, cache_key, parse_reply, prompt_input, selected_results,
)
from scripts.embedding_experiment import ROOT, check_queries, read_json, write_json


EMBEDDING_RUNS = ROOT / "artifacts" / "embedding_experiments"
OUTPUT = ROOT / "artifacts" / "reranking_experiments"


def load_run(directory):
    corpus = read_json(directory / "corpus.json")["documents"]
    judgments = check_queries(read_json(directory / "judgments.json"), corpus)
    report = read_json(directory / "D.json")
    summary = read_json(directory / "summary.json")
    if summary.get("error") or not any(item.get("configuration") == "D" for item in summary["completed"]):
        raise ValueError("Конфигурация D не завершена")
    if not (report["configuration"] == "D" and report["model"] == "gemini-embedding-2"
            and report["dimension"] == 768 and report["enriched"] is True):
        raise ValueError("Неверная конфигурация файла D.json")
    documents = {item["id"]: item for item in corpus}
    queries = {item["id"]: item for item in report["queries"]}
    if len(documents) != len(corpus) or len(queries) != len(report["queries"]) or queries.keys() != {item["id"] for item in judgments}:
        raise ValueError("Корпус и запросы D не согласованы")
    records = []
    for judgment in judgments:
        record = queries[judgment["id"]]
        if any(record.get(field) != judgment.get(field) for field in ("query", "relevance", "category")):
            raise ValueError("Запрос или разметка D не совпадают с judgments.json")
        ranking = record["ranking"]
        ids = [row["id"] for row in ranking]
        scores = [row["score"] for row in ranking]
        if len(ids) != len(documents) or set(ids) != documents.keys() or not all(
            type(score) in (float, int) and math.isfinite(score) and abs(score) <= 1.00001 for score in scores
        ) or sorted(scores, reverse=True) != scores:
            raise ValueError("Неверные ID, оценки или порядок в D.json")
        records.append({**judgment, "original_candidates": ranking[:10]})
    return documents, records


def latest_run(root=EMBEDDING_RUNS):
    for directory in sorted(root.iterdir(), reverse=True):
        if not directory.is_dir():
            continue
        try:
            load_run(directory)
        except (OSError, ValueError, TypeError, KeyError):
            continue
        return directory
    raise ValueError("Нет завершённого согласованного запуска D")


def metrics(records, strategy):
    available = [record for record in records if record["strategies"].get(strategy) is not None]
    judged = [record for record in available if record["relevance"] is not None]
    positive = [record for record in judged if record["relevance"]]
    negative = [record for record in judged if not record["relevance"]]

    def count(record):
        return len(record["strategies"][strategy])

    def hits(record):
        return sum(identity in record["relevance"] for identity in record["strategies"][strategy])

    def average(values):
        return mean(values) if values else None

    top = [query_metrics(record["strategies"][strategy], record["relevance"]) for record in positive]
    returned = sum(map(count, judged))
    total_hits = sum(map(hits, judged))
    return {
        "complete": len(available) == len(records), "queries_with_results": len(available),
        "positive": len(positive), "negative": len(negative),
        **{key: average([item[key] for item in top]) for key in ("HitRate@1", "HitRate@3", "HitRate@5", "MRR@5", "NDCG@5")},
        "Precision@5": average([hits(record) / 5 for record in judged]),
        "precision_returned_micro": total_hits / returned if returned else None,
        "Recall@5": average([hits(record) / len(record["relevance"]) for record in positive]),
        "mean_returned": average([count(record) for record in available]),
        "correct_negative_rejection": average([int(count(record) == 0) for record in negative]),
        "incorrect_positive_rejection": average([int(count(record) == 0) for record in positive]),
        "irrelevant_returned": returned - total_hits if judged else None,
    }


def historical_gemma(source, records, directory):
    if directory is None:
        return None
    summary = read_json(directory / "summary.json")
    if summary.get("model") != MODEL or Path(summary["source"]).resolve() != source.resolve():
        raise ValueError("Артефакт Gemma использует другую модель или запуск D")
    previous = read_json(directory / "rankings.json")
    by_id = {row["id"]: row for row in previous}
    if len(previous) != len(records) or by_id.keys() != {row["id"] for row in records}:
        raise ValueError("Наборы запросов Gemma и D различаются")
    for record in records:
        old = by_id[record["id"]]
        for field in ("query", "category", "relevance", "original_candidates"):
            if old.get(field) != record.get(field):
                raise ValueError("Запрос, разметка или кандидаты Gemma не совпадают с D")
        saved = [old["strategies"][strategy] for strategy in ("R2", "R3")]
        if any(value is not None for value in saved):
            identifiers = old["gemma_candidate_ids"]
            if list(identifiers.values()) != [item["id"] for item in record["original_candidates"]]:
                raise ValueError("Порядок кандидатов Gemma не совпадает с D")
            reply = parse_reply(json.dumps({"results": old["gemma_assessments"]}), identifiers)
            if saved != [selected_results(reply, identifiers, threshold) for threshold in (1, 2)]:
                raise ValueError("Историческая выдача Gemma не соответствует оценкам")
        record["strategies"].update(zip(("R2", "R3"), saved))
        record.update({key: value for key, value in old.items() if key.startswith("gemma_")})
    attempts = [item for row in previous for item in row.get("gemma_api_attempts", [])]
    return {"source": str(directory), "usage": summary["usage"], "model": MODEL,
            "prompt_version": summary.get("prompt_version"),
            "api_seconds": {
                "success": _latency([item["seconds"] for item in attempts if item.get("error") is None]),
                "failure": _latency([item["seconds"] for item in attempts if item.get("error") is not None]),
            }}


def _latency(values):
    if not values:
        return {"count": 0, "mean": None, "median": None, "p95": None, "max": None}
    return {"count": len(values), "mean": mean(values), "median": median(values),
            "p95": sorted(values)[math.ceil(.95 * len(values)) - 1], "max": max(values)}


def _attempts_usage(attempts):
    costs = [row.get("cost", {}).get("usd") if isinstance(row.get("cost"), dict) else None for row in attempts]
    usage = {"api_calls": len(attempts), "rerank_seconds": sum(row.get("api_seconds", row.get("seconds", 0)) for row in attempts),
             "estimated_usd": round(sum(costs), 10) if costs and None not in costs else None}
    uncached = [(row.get("cost") or {}).get("uncached_standard_usd") for row in attempts]
    usage["uncached_standard_usd"] = round(sum(uncached), 10) if uncached and None not in uncached else None
    for key in ("input_tokens", "output_tokens", "thinking_tokens"):
        known = [row[key] for row in attempts if type(row.get(key)) is int]
        usage[key] = sum(known) if known else None
        usage[f"{key}_missing_attempts"] = len(attempts) - len(known)
    return usage


def _failure_adjusted(records, strategy):
    evaluated = [
        {**row, "strategies": {**row["strategies"], strategy: row["strategies"][strategy] or []}}
        for row in records
    ]
    report = metrics(evaluated, strategy)
    negative = [row for row in records if row["relevance"] == {}]
    report["correct_negative_rejection"] = (
        mean([int(row["strategies"][strategy] == []) for row in negative]) if negative else None
    )
    report["failed_queries"] = sum(row["strategies"][strategy] is None for row in records)
    report["complete"] = report["failed_queries"] == 0
    report["successful_negative_rejections"] = sum(row["strategies"][strategy] == [] for row in negative)
    positive = [row for row in records if row["relevance"]]
    report["incorrect_positive_rejection"] = (
        mean([int(row["strategies"][strategy] == []) for row in positive]) if positive else None
    )
    report["positive_query_failure"] = (
        mean([int(row["strategies"][strategy] is None) for row in positive]) if positive else None
    )
    return report


def flash_report(records, attempts):
    measured = [row for row in records if row.get("flash_timing") is not None]
    successes = [row for row in measured if row["strategies"]["R4"] is not None]
    failures = [row for row in measured if row["strategies"]["R4"] is None]
    fresh = [row for row in measured if row.get("flash_api_attempts")]
    usage = _attempts_usage(attempts)
    complete_costs = [row["flash_usage"]["estimated_usd"] for row in fresh
                      if row["flash_usage"]["estimated_usd"] is not None]
    uncached_costs = [row["flash_usage"]["uncached_standard_usd"] for row in fresh
                      if row["flash_usage"]["uncached_standard_usd"] is not None]
    usage.update(
        successful_queries=sum(row["strategies"]["R4"] is not None for row in records),
        planned_queries=len(records),
        success_rate=mean([int(row["strategies"]["R4"] is not None) for row in records]) if measured else None,
        attempted_queries=len(fresh),
        valid_first_attempt_rate=mean([int(row["flash_api_attempts"][0]["error"] is None) for row in fresh]) if fresh else None,
        retries=sum(attempt["retry"] for attempt in attempts),
        deadline_exceeded=sum(row.get("flash_error", {}).get("reason") == "deadline_exceeded" for row in records),
        estimated_mean_usd_per_query_with_known_cost=mean(complete_costs) if complete_costs else None,
        queries_with_known_cost=len(complete_costs),
        mean_uncached_standard_usd=mean(uncached_costs) if uncached_costs else None,
        queries_with_known_uncached_estimate=len(uncached_costs),
        successful_output_under_100_tokens=sum(
            row["error"] is None and type(row.get("output_tokens")) is int and row["output_tokens"] < 100
            for row in attempts
        ),
    )
    timing = {
        group: {key: _latency([row["flash_timing"][key] for row in rows]) for key in (
            "quota_wait_seconds", "api_seconds", "retry_api_seconds", "retry_quota_wait_seconds", "retry_backoff_seconds",
            "validation_and_selection_seconds", "total_seconds",
        )}
        for group, rows in (("all", measured), ("success", successes), ("failure", failures))
    }
    timing["api_calls"] = {
        group: _latency([row["api_seconds"] for row in attempts if bool(row["api_response"]) is success])
        for group, success in (("http_success", True), ("http_failure", False))
    }
    timing["api_calls"]["valid_reply"] = _latency([row["api_seconds"] for row in attempts if row["error"] is None])
    timing["api_calls"]["invalid_reply"] = _latency([
        row["api_seconds"] for row in attempts if (row["error"] or {}).get("reason") == "invalid_flash_reply"
    ])
    usage["errors_by_reason"] = dict(sorted(Counter(
        row["flash_error"]["reason"] for row in records if "flash_error" in row
    ).items()))
    usage["http_errors_by_status"] = dict(sorted(Counter(
        row["error"]["http_status"] for row in attempts if row["error"] and row["error"]["http_status"] is not None
    ).items()))
    return usage, timing


def evaluate_run(
    source, output, cache, engine=None, *, use_cache=False, provider="gemma", gemma_source=None,
    flash_profile=flash.DEFAULT_PROFILE,
):
    documents, records = load_run(source)
    is_flash = provider == "flash-lite"
    model = flash.MODEL if is_flash else MODEL
    version = flash.PROMPT_VERSION if is_flash else PROMPT_VERSION
    prepare = flash.prompt_input if is_flash else prompt_input
    parse = flash.parse_reply if is_flash else parse_reply
    if is_flash and engine is not None:
        flash_profile = engine.profile
    key_for = (lambda payload: flash.cache_key(payload, flash_profile)) if is_flash else cache_key
    select = flash.selected_results if is_flash else selected_results
    label = "flash" if is_flash else "gemma"
    keys = ("R4", "R5") if is_flash else ("R2", "R3")
    for record in records:
        original = record["original_candidates"]
        record["strategies"] = {
            "R0": [item["id"] for item in original[:5]],
            "R1": [item["id"] for item in original if item["score"] >= .60][:5],
            **dict.fromkeys(("R2", "R3", *keys)),
        }
    previous = historical_gemma(source, records, gemma_source) if is_flash else None
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    consecutive_400 = 0
    stopped = None
    for index, record in enumerate(records):
        if not (engine or use_cache):
            continue
        candidates = [documents[item["id"]] for item in record["original_candidates"]]
        if not candidates:
            record["strategies"].update({key: [] for key in keys})
            continue
        clock = engine.clock if engine else time.monotonic
        started = clock()
        timing = {"quota_wait_seconds": 0.0, "retry_backoff_seconds": 0.0, "retry_quota_wait_seconds": 0.0}
        attempts = []
        record[f"{label}_api_attempts"] = attempts
        try:
            payload, identifiers = prepare(record["query"], candidates)
            record[f"{label}_candidate_ids"] = identifiers
            file = cache / f"{key_for(payload)}.json"
            overhead = clock()
            try:
                cached = read_json(file)
                validation = clock()
                reply = parse(json.dumps(cached), identifiers)
                timing["cache_validation_seconds"] = clock() - validation
                record[f"{label}_cache_hit"] = True
            except (OSError, ValueError, ExperimentError):
                if not engine:
                    raise ExperimentError("missing_cached_response", "rerank") from None
                if is_flash:
                    reply = engine.assess(payload, identifiers, attempts, timing, started_at=started)
                else:
                    reply = engine.assess(payload, identifiers, attempts)
                file_started = clock()
                write_json(file, reply)
                timing["cache_write_seconds"] = clock() - file_started
                record[f"{label}_cache_hit"] = False
            if is_flash and attempts:
                consecutive_400 = 0
            selection = clock()
            record[f"{label}_assessments"] = reply["scores" if is_flash else "results"]
            for key, threshold in zip(keys, (1, 2)):
                record["strategies"][key] = select(reply, identifiers, threshold)
            timing["selection_seconds"] = clock() - selection
            if record[f"{label}_cache_hit"]:
                timing["cache_lookup_seconds"] = selection - overhead
        except (ExperimentError, ValueError) as error:
            safe = error if isinstance(error, ExperimentError) else ExperimentError("invalid_candidate_context", "rerank")
            record[f"{label}_error"] = safe.as_dict()
            if is_flash and attempts:
                if diagnostic := attempts[-1].get("google_diagnostic"):
                    record["flash_error"]["google_diagnostic"] = diagnostic
                consecutive_400 = consecutive_400 + 1 if safe.status == 400 else 0
                if consecutive_400 >= 2:
                    stopped = {"reason": "repeated_http_400", "after_query": record["id"],
                               "unattempted_queries": len(records) - index - 1}
                    for pending in records[index + 1:]:
                        pending["flash_skip_reason"] = stopped["reason"]
                    break
            if not is_flash and (safe.status == 429 or safe.reason == "request_budget_exhausted"):
                break
        finally:
            if is_flash:
                timing.update(
                    api_seconds=sum(attempt["api_seconds"] for attempt in attempts),
                    retry_api_seconds=sum(attempt["api_seconds"] for attempt in attempts if attempt["retry"]),
                    validation_and_selection_seconds=(
                        sum(attempt["validation_seconds"] for attempt in attempts) + timing.get("selection_seconds", 0.0)
                        + timing.get("cache_validation_seconds", 0.0)
                    ),
                    total_seconds=clock() - started,
                )
                record["flash_timing"] = timing
                record["flash_usage"] = _attempts_usage(attempts)

    attempts = [attempt for row in records for attempt in row.get(f"{label}_api_attempts", [])]
    usage = _attempts_usage(attempts)
    strategies = ("R0", "R1", "R2", "R3")
    summary = {"source": str(source), "model": model, "prompt_version": version,
               "mode": "live" if engine else "cache-only" if use_cache else "offline-baseline"}
    if is_flash:
        strategies += keys
        overlap = [row for row in records if all(row["strategies"][key] is not None for key in ("R2", "R3", "R4", "R5"))]
        usage, timing = flash_report(records, attempts)
        summary.update(
            historical_gemma=previous, timing_seconds=timing, flash_profile=flash_profile, stopped=stopped,
            cache_config_version=flash.CACHE_CONFIG_VERSION,
            generation_config={key: value for key, value in flash.generation_config(10, flash_profile).items()
                               if key != "system_instruction"},
            run_limits=({"rpm": engine.rpm, "max_requests": engine.max_requests, "deadline": engine.deadline,
                         "attempt_timeout": engine.attempt_timeout, "retries": engine.retries,
                         "automatic_continuation": engine.automatic_continuation,
                         "fresh_client_per_request": engine.client_factory is not None} if engine else None),
            common_success_subset={"ids": [row["id"] for row in overlap],
                                   "metrics": {key: metrics(overlap, key) for key in strategies} if overlap else None},
            all_queries_failure_adjusted=(
                {key: _failure_adjusted(records, key) for key in keys} if engine or use_cache else None
            ),
        )
    else:
        usage.update(estimated_usd=0.0 if attempts and all(
            row.get("error") is None or row["error"]["reason"] == "invalid_gemma_reply" for row in attempts
        ) else None, pricing="Gemma 4 free tier; no published paid tariff")
    summary.update(metrics={key: metrics(records, key) for key in strategies}, usage=usage)
    write_json(output / "rankings.json", records)
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--provider", choices=("gemma", "flash-lite"), default="gemma")
    parser.add_argument("--flash-profile", choices=flash.PROFILES, default=flash.DEFAULT_PROFILE)
    parser.add_argument("--gemma-run", type=Path, help="Сохранённый запуск Gemma для сравнения R2/R3")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run-gemma", action="store_true", help="Явно разрешить запросы к Gemma")
    mode.add_argument("--run-flash-lite", action="store_true", help="Явно разрешить запросы к Flash Lite")
    mode.add_argument("--cache-only", action="store_true")
    parser.add_argument("--max-requests", type=int, default=12)
    parser.add_argument("--rpm", type=int)
    parser.add_argument("--deadline", type=float, default=flash.EXPERIMENT_DEADLINE)
    parser.add_argument("--attempt-timeout", type=float, default=flash.EXPERIMENT_ATTEMPT_TIMEOUT)
    args = parser.parse_args()
    provider = "flash-lite" if args.run_flash_lite else args.provider
    if args.run_gemma and provider == "flash-lite" or args.gemma_run and provider != "flash-lite":
        parser.error("Режим запроса или исторический артефакт не соответствует провайдеру")
    rpm = args.rpm if args.rpm is not None else (15 if provider == "flash-lite" else 5)
    if args.max_requests < 1 or rpm < 1 or not all(
        math.isfinite(value) and value > 0 for value in (args.deadline, args.attempt_timeout)
    ):
        parser.error("Лимиты должны быть положительными")
    try:
        source = args.source or latest_run()
        _, records = load_run(source)
        if args.gemma_run:
            for row in records:
                row["strategies"] = {}
            historical_gemma(source, records, args.gemma_run)
        output = args.output or OUTPUT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        with ExitStack() as stack:
            engine = None
            if args.run_gemma or args.run_flash_lite:
                load_dotenv(ROOT / ".env")
                key = os.environ.get("GEMINI_API_KEY")
                if not key:
                    parser.error("Нужен GEMINI_API_KEY")
                if args.run_flash_lite:
                    runner = stack.enter_context(asyncio.Runner())
                    quota = SharedGeminiQuota(LOCAL_RESULTS_DIR / ".gemini-quota.sqlite3", busy_timeout=.1)
                    engine = flash.FlashLiteReranker(
                        None, runner, quota, max_requests=args.max_requests, rpm=rpm,
                        deadline=args.deadline, attempt_timeout=args.attempt_timeout, profile=args.flash_profile,
                        retries=0, automatic_continuation=False,
                        client_factory=lambda: flash.create_reranker_client(
                            key, args.attempt_timeout, args.flash_profile, HttpCounter(),
                        ),
                    )
                else:
                    client = create_client(key, 60, HttpCounter())
                    stack.callback(client.close)
                    engine = GemmaReranker(client, max_requests=args.max_requests, rpm=rpm)
            report = evaluate_run(source, output, OUTPUT / "cache", engine, use_cache=args.cache_only,
                                  provider=provider, gemma_source=args.gemma_run, flash_profile=args.flash_profile)
        print("Отчёт", output)
        final = "R5" if provider == "flash-lite" else "R3"
        return int((args.run_gemma or args.run_flash_lite or args.cache_only) and not report["metrics"][final]["complete"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        print("Эксперимент остановлен", type(error).__name__)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
