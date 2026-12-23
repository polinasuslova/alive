
import asyncio
import json
import logging
import os
import time
from typing import Literal

import numpy as np
from pydantic import BaseModel

from backend.processing.gemini_quota import SharedGeminiQuota
from backend.processing.gemini_video import ExperimentError, HttpCounter
from backend.search import flash_lite_reranker as flash
from backend.search.embedding_core import DIMENSIONS
from backend.search.embedding_service import SearchEmbeddingError, make_vector, selected_model, stored_vector
from backend.storage.saves import user_folder
from backend.storage.yandex_storage import LOCAL_RESULTS_DIR, JsonStore, load_all_saves


QWEN_MODEL = "qwen3:4b-instruct"
SIMPLIFIED_SEARCH_MESSAGE = "Упрощённый поиск. Показываем сохранёнки по смысловому сходству."
logger = logging.getLogger(__name__)


class CandidateAssessment(BaseModel):
    id: str
    relevance: Literal[0, 1, 2, 3]


class RerankResult(BaseModel):
    assessments: list[CandidateAssessment]


def build_index(saves, *, model=None):
    if not saves:
        raise ValueError("Нет сохранённых видео")
    model = model or selected_model()
    vectors = [stored_vector(save, model) for save in saves]
    missing = sum(vector is None for vector in vectors)
    if missing:
        raise SearchEmbeddingError(
            f"Поиск временно недоступен: {missing} из {len(saves)} сохранений требуют совместимый вектор."
        )
    return saves, np.stack(vectors)


def retrieve_candidates(query, saves, matrix, top_k=10, *, model=None, root=LOCAL_RESULTS_DIR, user_id="legacy"):
    model = model or selected_model()
    # Protect callers that re-use an index after switching the configured model.
    if matrix.shape != (len(saves), DIMENSIONS[model]) or any(stored_vector(save, model) is None for save in saves):
        raise SearchEmbeddingError("Индекс и запрос используют несовместимые embeddings.")
    query_vector, _ = make_vector(query, model=model, role="query", root=root, scope=f"user-{user_id}")

    scores = matrix @ query_vector

    top_indices = np.argsort(scores)[::-1][:top_k]

    candidates = []

    for index in top_indices:
        save = saves[int(index)]

        candidates.append({
            "id": save["_save_id"],
            "save": save,
            "similarity": float(scores[index]),
        })

    return candidates


def _result(candidate):
    save = candidate["save"]
    return {
        "id": candidate["id"],
        "title": save["analysis"].get("title"),
        "summary": save["analysis"].get("summary"),
        "url": save.get("url"),
    }


def _flash_scores(query, candidates, root, user_id):
    started = time.monotonic()
    payload, ids = flash.prompt_input(query, [
        {"id": candidate["id"], "analysis": candidate["save"]["analysis"]} for candidate in candidates
    ])
    cache = JsonStore(local_root=root)
    path = f"{user_folder(user_id)}/rerank_cache/{flash.cache_key(payload)}.json"
    try:
        return flash.parse_reply(json.dumps(cache.read(path)), ids), ids
    except (OSError, ValueError, ExperimentError):
        pass

    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise ExperimentError("invalid_credentials", "rerank")
    quota = SharedGeminiQuota(root / ".gemini-quota.sqlite3", busy_timeout=.1)
    with asyncio.Runner() as runner:
        engine = flash.FlashLiteReranker(
            None, runner, quota, max_requests=1, rpm=15,
            deadline=flash.EXPERIMENT_DEADLINE, attempt_timeout=flash.EXPERIMENT_ATTEMPT_TIMEOUT,
            retries=0, automatic_continuation=False,
            client_factory=lambda: flash.create_reranker_client(
                key, flash.EXPERIMENT_ATTEMPT_TIMEOUT, flash.DEFAULT_PROFILE, HttpCounter(),
            ),
        )
        reply = engine.assess(
            payload, ids, [], {"quota_wait_seconds": 0.0, "retry_backoff_seconds": 0.0}, started_at=started,
        )
    try:
        cache.replace(path, reply)
    except OSError as error:
        logger.warning("Не удалось записать кэш реранкера (%s)", type(error).__name__)
    return reply, ids


def rank_search_results(query, candidates, *, root=LOCAL_RESULTS_DIR, user_id="legacy"):
    """Return display results and an optional notice for cosine-only search."""
    if not candidates:
        return [], None
    candidates = sorted(candidates, key=lambda candidate: candidate["similarity"], reverse=True)[:10]
    provider = os.environ.get("ALIVE_SEARCH_RERANKER", "flash-lite").strip().lower()
    try:
        if provider == "qwen":
            return rerank_candidates_qwen(query, candidates, max_results=5), None
        if provider != "flash-lite":
            raise ExperimentError("invalid_reranker_config", "rerank")
        reply, ids = _flash_scores(query, candidates, root, user_id)
        by_id = dict(zip(ids, candidates, strict=True))
        return [_result(by_id[identity]) for identity in flash.selected_results(reply, ids, 1)], None
    except Exception as error:
        reason = error.reason if isinstance(error, ExperimentError) else type(error).__name__
        logger.warning("Реранкинг недоступен (%s)", reason)
        fallback = [candidate for candidate in candidates if candidate["similarity"] >= 0.60]
        notice = SIMPLIFIED_SEARCH_MESSAGE if fallback else (
            "Упрощённый поиск. Среди сохранёнок нет достаточно близких по смыслу."
        )
        return [_result(candidate) for candidate in fallback[:5]], notice


def rerank_candidates_qwen(
    query: str,
    candidates: list[dict],
    max_results: int = 3,
):
    if not candidates:
        return []

    descriptions = []

    for candidate in candidates:
        analysis = candidate["save"]["analysis"]

        descriptions.append({
            "id": candidate["id"],
            "title": analysis.get("title"),
            "category": analysis.get("category"),
            "summary": analysis.get("summary"),
            "search_text": analysis.get("search_text"),
            "suggested_action": analysis.get("suggested_action"),
            "mentioned_items": analysis.get(
                "mentioned_items", []
            ),
            "key_details": analysis.get(
                "key_details", []
            ),
        })

    from ollama import chat

    response = chat(
        model=QWEN_MODEL,
        messages=[
            {
                "role": "system",
                "content": """
Ты отвечаешь за семантический поиск сохранённых идей
в приложении Alive.

Пользователь описывает потребность или ситуацию.
Тебе передают кандидатов, найденных по embeddings.

Твоя задача — оценить, насколько КАЖДАЯ сохранёнка
поможет пользователю выполнить его запрос.

Сначала определи:
- основное действие или потребность пользователя;
- цель этого действия;
- ограничения: место, время, компания, бюджет
  и другие явно указанные условия.

Затем независимо оцени каждого кандидата:

3 — Прямое соответствие.
Сохранёнка непосредственно помогает выполнить запрос.

2 — Полезная альтернатива.
Сохранёнка предлагает другой способ достичь той же
цели, не противоречащий условиям пользователя.

1 — Только косвенная связь.
Сохранёнка относится к похожей теме, но не помогает
выполнить основное действие пользователя.

0 — Не соответствует запросу.

Важные правила:

1. Оценивай возможность выполнить запрос, а не просто
   сходство ключевых слов.

2. Сохраняй основное действие пользователя.
   Например, "куда сходить" означает посещение
   места или события, а не домашний досуг.

3. Учитывай контекст и цель пользователя.
   Подходящая сохранёнка не обязана использовать
   те же слова, что и запрос.

4. Не требуй буквального совпадения формулировок.
   Например, ролик о театрах может хорошо отвечать
   на запрос "куда сходить вечером".

5. Не включай сохранёнки только потому, что они
   теоретически могут быть связаны с ситуацией.
   Сохранёнка должна реально помогать выполнить запрос.

6. Если пользователь ищет помощь по широкой теме,
   полезными могут быть разные её аспекты.
   Например, подготовка к экзамену может включать
   учебные материалы, стратегии и разбор заданий.

7. Учитывай явно указанные временные и географические
   ограничения. Не утверждай, что мероприятие
   актуально, если информации об этом нет.

8. Не придумывай свойства сохранёнок, которых нет
   в переданных данных.

9. Оцени ВСЕХ переданных кандидатов.
   Каждому ID присвой ровно одну оценку от 0 до 3.

10. Не выбирай заранее фиксированное число результатов.
    Не повышай оценки ради заполнения выдачи.

Верни assessments — список объектов с полями:
- id: исходный ID кандидата;
- relevance: целое число от 0 до 3.

Используй только переданные ID.
Не пропускай кандидатов.
Не добавляй объяснений вне JSON.
""",
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "query": query,
                        "candidates": descriptions,
                    },
                    ensure_ascii=False,
                ),
            },
        ],
        format=RerankResult.model_json_schema(),
        options={
            "temperature": 0,
            "num_ctx": 8192,
            "num_predict": 1024,
        },
    )

    ranking = RerankResult.model_validate_json(
        response.message.content
    )

    candidates_by_id = {
        candidate["id"]: candidate
        for candidate in candidates
    }

    scored_candidates = []
    seen = set()

    for assessment in ranking.assessments:
        candidate = candidates_by_id.get(assessment.id)

        if candidate is None or assessment.id in seen:
            continue

        seen.add(assessment.id)

        scored_candidates.append({
            "candidate": candidate,
            "relevance": assessment.relevance,
        })

    missing_ids = set(candidates_by_id) - seen

    if missing_ids:
        print(
            f"Внимание: Qwen не оценила "
            f"{len(missing_ids)} кандидатов"
        )

    relevant_candidates = [
        item
        for item in scored_candidates
        if item["relevance"] >= 2
    ]

    relevant_candidates.sort(
        key=lambda item: (
            item["relevance"],
            item["candidate"]["similarity"],
        ),
        reverse=True,
    )

    return [_result(item["candidate"]) for item in relevant_candidates[:max_results]]


def load_search_data(user_id="legacy"):
    print(f"Загружаем сохранёнки пользователя {user_id}...")

    saves = load_all_saves(user_id)
    indexed_saves, matrix = build_index(saves)

    print(f"Всего загружено: {len(saves)}")
    print(f"Готово к поиску: {len(indexed_saves)}")

    return indexed_saves, matrix


if __name__ == "__main__":
    saves, matrix = load_search_data()

    while True:
        query = input(
            "\nЧто хочешь найти? "
        ).strip()

        if query.lower() in {"exit", "quit"}:
            break

        if query.lower() == "reload":
            saves, matrix = load_search_data()
            continue

        if not query:
            continue

        print("\nИщем кандидатов...")

        candidates = retrieve_candidates(
            query,
            saves,
            matrix,
            top_k=10,
        )

        print("\nКандидаты по embeddings:")

        for candidate in candidates:
            title = candidate["save"]["analysis"].get(
                "title", "Без названия"
            )

            print(
                f"{candidate['similarity']:.3f} — {title}"
            )

        print("\nЗапускаем LLM reranking...")

        results, notice = rank_search_results(query, candidates)
        if notice:
            print(notice)

        if not results:
            if not notice:
                print("Подходящих сохранёнок не найдено.")
            continue

        print("\n✨ Вот что мы нашли для тебя!\n")

        for i, result in enumerate(results, start=1):
            print(f"{i}. {result['title']}")
            print(f"{result['summary']}")
            print(f"🔗 {result['url']}\n")
