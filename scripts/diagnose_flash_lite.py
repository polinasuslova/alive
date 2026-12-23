"""Probe Flash Lite with synthetic candidates or up to two saved D queries."""

import argparse
import asyncio
import json
import os
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv

from backend.processing.gemini_quota import SharedGeminiQuota
from backend.processing.gemini_video import ExperimentError, HttpCounter, create_client
from backend.search import flash_lite_reranker as flash
from backend.storage.yandex_storage import LOCAL_RESULTS_DIR
from scripts.embedding_experiment import ROOT, read_json, write_json
from scripts.reranking_experiment import OUTPUT, load_run

DEADLINE = flash.EXPERIMENT_DEADLINE
ATTEMPT_TIMEOUT = flash.EXPERIMENT_ATTEMPT_TIMEOUT


def fixture():
    # Keep the original cardinality of ten to exercise the exact array bounds.
    candidates = [
        {"id": f"fixture-{index}", "analysis": {"title": title, "search_text": detail}}
        for index, (title, detail) in enumerate((
            ("Яблочный чай", "Рецепт горячего чая с яблоками и корицей."),
            ("Книжная полка", "Книги о природе."), ("Акварель", "Урок рисования."),
            ("Прогулка", "Маршрут по парку."), ("Тушёные овощи", "Рецепт ужина."),
            ("Парк", "Городские прогулки."), ("Оркестр", "Запись концерта."),
            ("Фотоальбом", "Идея оформления."), ("Бумажные цветы", "Идея для декора."),
            ("Утренняя зарядка", "Упражнения для дома."),
        ), 1)
    ]
    return flash.prompt_input("В какой сохранёнке был рецепт яблочного чая?", candidates)


def wire_snapshot(request, payload, count):
    body = json.loads(request.content)
    if not isinstance(body, dict):
        return {"json_type": type(body).__name__}
    expected = {"model": flash.MODEL, **flash.generation_config(count, "interactions")}
    params = {}
    for key, value in expected.items():
        if key not in body:
            params[key] = {"missing": True}
        elif json.dumps(body[key], sort_keys=True) != json.dumps(value, sort_keys=True):
            params[key] = {"differs_from_expected": True, "json_type": type(body[key]).__name__}
        else:
            params[key] = {"matches_prompt": True} if key == "system_instruction" else body[key]
    return {
        "endpoint": "POST /v1beta/interactions" if (
            request.method == "POST" and request.url.path == "/v1beta/interactions"
        ) else "other",
        "parameters": params,
        "input": {"matches_prepared_input": body.get("input") == payload,
                  "utf8_bytes": len(payload.encode()), "candidate_count": count},
        "extra_parameters": {field: field in body for field in ("continuation_token", "previous_interaction_id")},
        "unknown_parameter_count": len(body.keys() - expected.keys() - {
            "input", "continuation_token", "previous_interaction_id",
        }),
        "transport_timeout_seconds": {
            phase: value for phase in ("connect", "read", "write", "pool")
            if type(value := request.extensions.get("timeout", {}).get(phase)) in (int, float)
        },
    }


def probe(payload, ids, key, quota, profile, *, offline=False):
    attempts, wire = [], []
    timing = {"quota_wait_seconds": 0.0, "retry_backoff_seconds": 0.0}
    report = {"attempts": attempts, "scores": None, "error": None, "timing": timing, "wire": wire}

    def observe(request):
        if wire:
            raise ExperimentError("diagnostic_http_budget_exhausted", "rerank")
        wire.append(wire_snapshot(request, payload, len(ids)))

    def offline_response(_request):
        return httpx.Response(200, json={"id": "offline", "status": "completed", "outputs": []})

    transport = httpx.MockTransport(offline_response) if offline else None
    try:
        with ExitStack() as stack:
            counter = HttpCounter()
            client = (
                flash.create_reranker_client(key, ATTEMPT_TIMEOUT, profile, counter, observe=observe,
                                             transport=transport)
                if profile == "interactions" else create_client(key, ATTEMPT_TIMEOUT, counter)
            )
            stack.callback(client.close)
            runner = stack.enter_context(asyncio.Runner())
            stack.callback(lambda: runner.run(client.aio.aclose()))
            engine = flash.FlashLiteReranker(
                client, runner, quota, max_requests=1, rpm=15, profile=profile,
                deadline=DEADLINE, attempt_timeout=ATTEMPT_TIMEOUT, retries=0, automatic_continuation=False,
            )
            if offline:
                # Exercise the SDK serializer via the real request path with a network-free transport.
                runner.run(engine._invoke(payload, flash.generation_config(len(ids)), ATTEMPT_TIMEOUT))
            else:
                report["scores"] = engine.assess(payload, ids, attempts, timing)["scores"]
    except ExperimentError as error:
        report["error"] = error.as_dict()
    except Exception:
        # An SDK error can carry a request, credentials or its private input.
        report["error"] = {"operation": "rerank", "reason": "diagnostic_setup_failed"}
    return report


def saved_inputs(source, query_ids):
    documents, rows = load_run(source)
    by_id = {row["id"]: row for row in rows}
    return {
        key: flash.prompt_input(by_id[key]["query"], [
            documents[item["id"]] for item in by_id[key]["original_candidates"]
        ])
        for key in query_ids
    }


def compare_wire(baseline, request):
    differences = [
        key for key in baseline.keys() | request.keys()
        if key not in {"input", "transport_timeout_seconds"} and baseline.get(key) != request.get(key)
    ]
    return {"configuration_differences": sorted(differences),
            "input_size_difference_bytes": request["input"]["utf8_bytes"] - baseline["input"]["utf8_bytes"],
            "candidate_count_difference": request["input"]["candidate_count"] - baseline["input"]["candidate_count"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true", help="Разрешить один вызов на каждый выбранный запрос")
    mode.add_argument("--wire-only", action="store_true", help="Сериализовать запросы без сети")
    parser.add_argument("--profile", choices=flash.DIAGNOSTIC_PROFILES, default=flash.DEFAULT_PROFILE)
    parser.add_argument("--source", type=Path, help="Каталог готовых результатов конфигурации D")
    parser.add_argument("--query-id", action="append", default=[], help="ID готового запроса, до двух")
    parser.add_argument("--compare-query-id", help="ID контрольного запроса для сериализации без сети")
    parser.add_argument("--bypass-cache", action="store_true", help="Игнорировать сохранённые оценки")
    args = parser.parse_args()
    if bool(args.source) != bool(args.query_id) or args.compare_query_id and not args.source:
        parser.error("Для сохранённых запросов укажите --source и --query-id")
    if len(args.query_id) > 2 or len(set(args.query_id)) != len(args.query_id):
        parser.error("Допускаются до двух разных --query-id")
    if (args.source or args.wire_only) and args.profile != "interactions":
        parser.error("Сохранённые запросы и сравнение сериализации доступны для Interactions")
    requested = args.query_id or ["synthetic"]
    controls = [args.compare_query_id] if args.compare_query_id else []
    try:
        inputs = saved_inputs(args.source, requested + controls) if args.source else {"synthetic": fixture()}
    except (OSError, KeyError, TypeError, ValueError):
        parser.error("Не удалось подготовить выбранные запросы из конфигурации D")
    key, quota = "offline-placeholder", None
    if args.live:
        load_dotenv(ROOT / ".env")
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            parser.error("Нужен GEMINI_API_KEY")
        quota = SharedGeminiQuota(LOCAL_RESULTS_DIR / ".gemini-quota.sqlite3", busy_timeout=.1)

    report = {"model": flash.MODEL, "profile": args.profile, "max_requests": len(requested) if args.live else 0,
              "deadline_seconds": DEADLINE, "attempt_timeout_seconds": ATTEMPT_TIMEOUT,
              "retries": 0, "automatic_continuation": False, "fresh_client_per_request": True}
    baseline = None
    if controls:
        baseline = probe(*inputs[controls[0]], "offline-placeholder", None, args.profile, offline=True)
        report["offline_control"] = {"query_id": controls[0], **baseline}
    results = []
    for query_id in requested:
        payload, ids = inputs[query_id]
        cached = None
        if args.source and args.live and not args.bypass_cache:
            try:
                cached = flash.parse_reply(json.dumps(read_json(
                    OUTPUT / "cache" / f"{flash.cache_key(payload, args.profile)}.json"
                )), ids)
            except (OSError, ValueError, ExperimentError):
                pass
        result = (
            {"scores": cached["scores"], "attempts": [], "error": None, "wire": []}
            if cached is not None else probe(payload, ids, key, quota, args.profile, offline=args.wire_only)
        )
        if baseline and baseline["wire"] and result["wire"]:
            result["comparison_to_offline_control"] = compare_wire(baseline["wire"][0], result["wire"][0])
        results.append({"query_id": query_id, "cache_hit": cached is not None, **result})
    if args.source:
        report.update(cache_bypassed=args.bypass_cache, queries=results)
    else:
        report.update(results[0])
    path = OUTPUT / "diagnostics" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ.json")
    write_json(path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("Отчёт", path)
    return int(any(result["error"] is not None for result in results) or bool(baseline and baseline["error"]))


if __name__ == "__main__":
    raise SystemExit(main())
