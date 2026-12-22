
import json
from typing import Literal

import numpy as np
from ollama import chat
from pydantic import BaseModel

from backend.search.embeddings import make_query_embedding, MODEL_NAME
from backend.storage.yandex_storage import load_all_saves


QWEN_MODEL = "qwen3:4b-instruct"


class CandidateAssessment(BaseModel):
    id: str
    relevance: Literal[0, 1, 2, 3]


class RerankResult(BaseModel):
    assessments: list[CandidateAssessment]


def build_index(saves):
    valid_saves = []
    vectors = []

    for save in saves:
        analysis = save.get("analysis", {})
        embedding = analysis.get("embedding", {})

        if embedding.get("model") != MODEL_NAME:
            continue

        vector = np.asarray(
            embedding.get("vector", []),
            dtype=np.float32,
        )

        if vector.shape != (384,):
            continue

        norm = np.linalg.norm(vector)

        if not np.isfinite(norm) or norm == 0:
            continue

        valid_saves.append(save)
        vectors.append(vector / norm)

    if not vectors:
        raise ValueError(
            "Нет сохранёнок с подходящими embeddings"
        )

    matrix = np.stack(vectors)

    return valid_saves, matrix


def retrieve_candidates(
    query: str,
    saves: list[dict],
    matrix: np.ndarray,
    top_k: int = 10,
):
    query_vector = np.asarray(
        make_query_embedding(query),
        dtype=np.float32,
    )

    norm = np.linalg.norm(query_vector)

    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Некорректный embedding запроса")

    query_vector = query_vector / norm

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


def rerank_candidates(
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

    print("\nОтвет Qwen до обработки:")
    print(response.message.content)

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

    print("\nОценки Qwen:")

    for item in scored_candidates:
        candidate = item["candidate"]

        title = candidate["save"]["analysis"].get(
            "title", "Без названия"
        )

        print(f"{item['relevance']} — {title}")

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

    results = []

    for item in relevant_candidates[:max_results]:
        candidate = item["candidate"]
        save = candidate["save"]

        results.append({
            "id": candidate["id"],
            "title": save["analysis"].get("title"),
            "summary": save["analysis"].get("summary"),
            "url": save.get("url"),
        })

    return results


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

        results = rerank_candidates(
            query,
            candidates,
            max_results=3,
        )

        if not results:
            print("Подходящих сохранёнок не найдено.")
            continue

        print("\n✨ Вот что мы нашли для тебя!\n")

        for i, result in enumerate(results, start=1):
            print(f"{i}. {result['title']}")
            print(f"{result['summary']}")
            print(f"🔗 {result['url']}\n")
