import gradio as gr

from backend.processing.process_reel import InvalidAnalysisJSONError, process_reel


def analyze(url):
    try:
        return process_reel(url)
    except InvalidAnalysisJSONError as error:
        raise gr.Error(
            "Qwen не смогла сформировать корректный анализ. "
            "Попробуйте ещё раз."
        ) from error


def main():
    demo = gr.Interface(
        fn=analyze,
        inputs=gr.Textbox(
            label="Ссылка на Instagram Reels",
            placeholder="https://www.instagram.com/reel/...",
        ),
        outputs=gr.JSON(label="Результат анализа"),
        title="Alive — Reels Analyzer",
        description="Вставьте ссылку на Reels для анализа",
        submit_btn="Проанализировать",
    )

    demo.queue(default_concurrency_limit=1)
    demo.launch(server_name="127.0.0.1", share=False, show_error=False)


if __name__ == "__main__":
    main()
