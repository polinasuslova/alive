import gradio as gr

from backend.search.search import (
    load_search_data,
    retrieve_candidates,
    rank_search_results,
)


def search_alive(query, *, saves, matrix):
    query = query.strip()

    if not query:
        yield "Напиши, что хочешь найти ✨"
        return

    print(f"Получен запрос: {query}", flush=True)

    yield (
        "### 🔎 Ищем подходящие сохранёнки...\n\n"
        "Сравниваем твой запрос с сохранёнными идеями."
    )

    try:
        candidates = retrieve_candidates(
            query,
            saves,
            matrix,
            top_k=10,
        )

        yield (
            "### ✨ Подбираем сохранёнки для тебя...\n\n"
            "Нашли потенциально подходящие идеи. "
            "Сейчас проверяем, какие из них лучше всего "
            "отвечают твоему запросу."
        )

        results, notice = rank_search_results(query, candidates)

    except Exception as error:
        print(f"Ошибка поиска: {error}", flush=True)
        raise gr.Error(
            "Не удалось выполнить поиск. Попробуй ещё раз."
        ) from error

    print("Поиск завершён", flush=True)

    if not results:
        if notice:
            yield notice
            return
        yield (
            "### Пока ничего не нашлось 🥺\n\n"
            "Попробуй немного изменить запрос."
        )
        return

    output = ["### ✨ Вот что мы нашли для тебя!"]
    if notice:
        output.append(notice)

    for i, result in enumerate(results, start=1):
        title = result.get("title") or "Без названия"
        summary = result.get("summary") or ""
        url = result.get("url")

        block = (
            f"### {i}. {title}\n\n"
            f"{summary}"
        )

        if url and url.startswith(
            ("https://www.instagram.com/", "https://instagram.com/")
        ):
            block += f"\n\n[🔗 Открыть Reels]({url})"

        output.append(block)

    yield "\n\n---\n\n".join(output)


def main():
    saves, matrix = load_search_data()

    def search(query):
        yield from search_alive(query, saves=saves, matrix=matrix)

    demo = gr.Interface(
        fn=search,
        inputs=gr.Textbox(
            label="Что хочешь найти?",
            placeholder="Например, куда сходить вечером с парнем?",
            lines=2,
        ),
        outputs=gr.Markdown(),
        title="Alive — поиск сохранёнок",
        description=(
            "Опиши, что хочешь найти или сделать, "
            "а Alive подберёт подходящие сохранёнки."
        ),
        submit_btn="Найти",
        clear_btn="Очистить",
    )

    demo.queue(default_concurrency_limit=1)
    demo.launch(server_name="127.0.0.1", share=False, show_error=False)


if __name__ == "__main__":
    main()
