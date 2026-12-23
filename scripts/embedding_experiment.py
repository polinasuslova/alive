"""Prepare and evaluate an immutable corpus of previously analyzed Alive videos."""

import argparse
import json
import os
import re
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from backend.processing.gemini_video import ExperimentError, HttpCounter, create_client
from backend.search.embedding_experiment import (
    CONFIGURATIONS, GEMINI_MODEL, EmbeddingCache, EmbeddingExperiment, evaluate,
)
from backend.storage.saves import INSTAGRAM_CONTENT_ID, PRIVATE_CONTENT_ID, instagram_identity
from backend.storage.yandex_storage import JsonStore


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts" / "embedding_experiments"
QUERY_TEMPLATE = Path(__file__).with_name("embedding_queries.json")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as file:
        pending = Path(file.name)
        try:
            json.dump(value, file, ensure_ascii=False, indent=2)
            file.write("\n")
            file.close()
            pending.replace(path)
        finally:
            file.close()
            pending.unlink(missing_ok=True)


def local_rows(directory, origin):
    if not directory.is_dir():
        raise ValueError(f"Каталог для {origin} отсутствует")
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() != ".json" or not path.is_file():
            continue
        name = f"{origin}/{path.relative_to(directory).as_posix()}"
        try:
            yield name, read_json(path)
        except (ValueError, OSError):
            yield name, None


def yandex_rows(store, folder):
    if not re.fullmatch(r"app:/saves(?:/[A-Za-z0-9_-]+)?", folder):
        raise ValueError("Разрешён только app:/saves или конкретная папка владельца внутри него")
    for name in sorted(store.entries(folder)):
        if name.endswith(".json"):
            path = f"{folder}/{name}"
            yield path, store.read(path)


def _identity(data):
    metrics = data.get("metrics") or {}
    url = data.get("url") or data.get("canonical_url") or metrics.get("source_url")
    if isinstance(url, str):
        try:
            return instagram_identity(url)[0]
        except ValueError:
            pass
    declared = data.get("content_id") or metrics.get("video_id")
    if isinstance(declared, str) and re.fullmatch(
        f"(?:{INSTAGRAM_CONTENT_ID}|{PRIVATE_CONTENT_ID}|sha256_[0-9a-f]{{64}})", declared,
    ):
        return declared
    return None


def build_corpus(rows):
    grouped = {}
    rejected = []
    counts = Counter()
    for name, data in rows:
        analysis = data.get("analysis") if isinstance(data, dict) else None
        if not isinstance(analysis, dict) or not isinstance(analysis.get("search_text"), str) or not analysis["search_text"].strip():
            continue
        origin = "gemini" if name.startswith("gemini/") else "legacy"
        counts[origin] += 1
        identity = _identity(data)
        if not identity or data.get("embedding_pending"):
            rejected.append({"source": name, "reason": "missing_stable_id_or_pending_analysis"})
            continue
        meta = data.get("analysis_metadata") or {}
        anything_experimental = "_test_" in name or "case-" in name
        preference = (origin == "gemini", not anything_experimental, meta.get("analyzed_at") or "", name)
        selected = {
            "id": identity, "source": name, "origin": origin,
            "analysis_metadata": meta or None,
            "analysis": {key: analysis[key] for key in
                         ("title", "category", "summary", "search_text", "mentioned_items", "key_details", "tags")
                         if key in analysis},
        }
        grouped.setdefault(identity, []).append((preference, selected))
    documents = []
    duplicates = []
    for identity, candidates in sorted(grouped.items()):
        candidates.sort(key=lambda item: item[0], reverse=True)
        chosen = candidates[0][1]
        documents.append(chosen)
        if len(candidates) > 1:
            duplicates.append({
                "id": identity, "selected": chosen["source"],
                "excluded": [candidate["source"] for _, candidate in candidates[1:]],
            })
    if not documents:
        raise ValueError("Нет JSON с анализом и проверяемым идентификатором")
    return {"source_counts": dict(counts), "documents": documents, "duplicates": duplicates, "rejected": rejected}


def check_queries(queries, corpus):
    known = {doc["id"] for doc in corpus}
    seen = set()
    if not isinstance(queries, list) or not queries:
        raise ValueError("Нужен непустой список запросов")
    for item in queries:
        if not isinstance(item, dict):
            raise ValueError("Некорректная запись запроса")
        identity, text = item.get("id"), item.get("query")
        if not isinstance(identity, str) or not identity or identity in seen or not isinstance(text, str) or not text.strip():
            raise ValueError("У запроса должен быть уникальный ID и текст")
        seen.add(identity)
        relevance = item.get("relevance")
        if relevance is not None and (
            not isinstance(relevance, dict) or not relevance.keys() <= known
            or any(type(grade) is not int or grade not in {1, 2, 3} for grade in relevance.values())
        ):
            raise ValueError("Разметка должна содержать известные ID и оценки 1–3")
    return queries



def write_review_guide(path, manifest, queries):
    lines = [
        "# Проверка релевантности", "",
        "Скопируйте judgments.draft.json в judgments.json и проверьте каждый запрос по всему списку документов.",
        "Укажите 3 для прямого ответа, 2 для полезного и 1 для косвенно релевантного.",
        "Пустой объект {} означает проверенное отсутствие подходящих документов.",
        "Для спорных случаев укажите факты из выбранного анализа в review_note.", "", "## Запросы", "",
    ]
    lines.extend(f"- `{query['id']}` — {query['query']}" for query in queries)
    lines.extend(["", "## Документы", ""])
    for document in manifest["documents"]:
        analysis = document["analysis"]
        lines.extend([
            f"### {analysis.get('title') or 'Без названия'}", "",
            f"ID: `{document['id']}` · Источник: `{document['source']}`", "",
            analysis["search_text"], "",
        ])
        for key in ("mentioned_items", "key_details"):
            if analysis.get(key):
                lines.append(f"- {key}: " + "; ".join(map(str, analysis[key])))
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def validate_review(args):
    manifest = read_json(args.corpus)
    queries = check_queries(read_json(args.judgments), manifest["documents"])
    pending = [query["id"] for query in queries if query["relevance"] is None]
    if pending:
        print("Остались непроверенные запросы:", ", ".join(pending))
        return 1
    positives = sum(bool(query["relevance"]) for query in queries)
    if not positives:
        print("Для расчёта метрик нужен хотя бы один запрос с релевантным документом.")
        return 1
    print(f"Разметка проверена: {positives} запросов с релевантными документами, {len(queries) - positives} без них.")
    return 0

def local_setup(args):
    groups = []
    for index, directory in enumerate(args.legacy_dir, start=1):
        groups.append(local_rows(directory, f"legacy-{index}"))
    for index, directory in enumerate(args.gemini_dir, start=1):
        # The source type intentionally also controls deduplication precedence.
        groups.append(local_rows(directory, "gemini" if index == 1 else f"gemini/{index}"))
    if args.yandex_folder:
        store = JsonStore.from_env()
        if not store.token:
            raise ValueError("Для чтения Яндекс Диска нужен YANDEX_DISK_TOKEN")
        groups.append(yandex_rows(store, args.yandex_folder))
    manifest = build_corpus(row for group in groups for row in group)
    for origin, expected in (("legacy", args.expect_legacy), ("gemini", args.expect_gemini)):
        actual = manifest["source_counts"].get(origin, 0)
        if expected is not None and actual != expected:
            raise ValueError(f"{origin}: ожидалось JSON с анализом {expected}, найдено {actual}")
    write_json(args.output, manifest)
    draft = args.output.with_name("judgments.draft.json")
    queries = read_json(QUERY_TEMPLATE)
    if not draft.exists():
        write_json(draft, queries)
    write_review_guide(args.output.with_name("review.md"), manifest, queries)
    print("JSON по источникам:", manifest["source_counts"])
    print("Уникальных документов:", len(manifest["documents"]))
    print("Корпус:", args.output)
    return 0


def run(args):
    if args.rpm <= 0 or args.max_requests <= 0:
        raise ValueError("Лимиты должны быть положительными")
    manifest = read_json(args.corpus)
    corpus = manifest["documents"]
    queries = check_queries(read_json(args.judgments), corpus)
    configs = list(dict.fromkeys(args.config or CONFIGURATIONS.keys()))
    needs_gemini = any(CONFIGURATIONS[config][0] == GEMINI_MODEL for config in configs)
    counter = HttpCounter()
    client = None
    if needs_gemini:
        load_dotenv(ROOT / ".env")
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY отсутствует")
        client = create_client(key, 60, counter)
    start = datetime.now(timezone.utc)
    output = args.output or ARTIFACTS / start.strftime("%Y%m%dT%H%M%S.%fZ")
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    engine = EmbeddingExperiment(
        EmbeddingCache(ARTIFACTS / "cache"), gemini=client, max_requests=args.max_requests, rpm=args.rpm,
    )
    results = []
    error = None
    snapshot = engine.snapshot()
    try:
        # Keep the exact document variants and judgments with the evaluation.
        write_json(output / "corpus.json", manifest)
        write_json(output / "judgments.json", queries)
        for config in configs:
            report = evaluate(engine, corpus, queries, config)
            write_json(output / f"{config}.json", report)
            results.append({key: value for key, value in report.items() if key != "queries"})
    except ExperimentError as failure:
        error = failure.as_dict()
    except Exception as failure:
        error = {"operation": "evaluation", "reason": type(failure).__name__}
    finally:
        if client:
            client.close()
        write_json(output / "summary.json", {
            "started_at": start.isoformat(), "planned_configurations": configs, "completed": results,
            "http_requests": counter.requests, "usage": engine.metrics_since(snapshot),
            "error": error, "judgments_file": args.judgments.name,
            "judgment_statuses": dict(Counter(query.get("review_status", "unspecified") for query in queries)),
        })
    print("Результаты:", output)
    if error:
        print("Эксперимент остановлен:", error["reason"])
    return int(error is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Подготовить корпус без вызовов моделей")
    prepare.add_argument("--legacy-dir", type=Path, action="append", default=[])
    prepare.add_argument("--gemini-dir", type=Path, action="append", default=[])
    prepare.add_argument("--yandex-folder")
    prepare.add_argument("--expect-legacy", type=int)
    prepare.add_argument("--expect-gemini", type=int)
    prepare.add_argument("--output", type=Path, default=ARTIFACTS / "dataset" / "corpus.json")
    review = commands.add_parser("check-judgments", help="Проверить ручную разметку без вызовов моделей")
    review.add_argument("--corpus", type=Path, required=True)
    review.add_argument("--judgments", type=Path, required=True)
    test = commands.add_parser("run", help="Посчитать embeddings и оценить выдачу без реранкера")
    test.add_argument("--corpus", type=Path, required=True)
    test.add_argument("--judgments", type=Path, required=True)
    test.add_argument("--config", choices=CONFIGURATIONS, action="append")
    test.add_argument("--output", type=Path)
    test.add_argument("--max-requests", type=int, default=100)
    test.add_argument("--rpm", type=int, default=10)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            return local_setup(args)
        if args.command == "check-judgments":
            return validate_review(args)
        return run(args)
    except (ValueError, ImportError) as error:
        # Input validation messages are written by this CLI. Do not print provider errors with URLs.
        print(str(error) if type(error) is ValueError else "Установите зависимости рабочего пайплайна.")
    except Exception as error:
        print("Не удалось выполнить операцию:", type(error).__name__)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
