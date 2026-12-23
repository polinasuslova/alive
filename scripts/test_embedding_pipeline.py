"""Smoke-test the real save/search integration with a synthetic analysis and temporary storage."""

import argparse
import tempfile
from pathlib import Path
from unittest.mock import patch

from backend.search import embedding_service
from backend.search.search import build_index, retrieve_candidates
from backend.storage.saves import instagram_identity, load_user_saves, save_content
from backend.storage.yandex_storage import JsonStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-embeddings", action="store_true", help="Явно выполнить два запроса embeddings в Gemini")
    args = parser.parse_args()
    model = embedding_service.GEMINI_MODEL
    url = "https://www.instagram.com/reel/AliveSmokeFixture/"
    content_id, _ = instagram_identity(url)
    analysis = {"title": "Осенний чай", "category": "Рецепты", "search_text": "Чай с яблоками и корицей."}

    def smoke():
        with tempfile.TemporaryDirectory(prefix="alive-embedding-") as directory:
            root = Path(directory)
            store = JsonStore(local_root=root)

            def complete(content):
                return embedding_service.complete_content(content, model=model, root=root)

            save_content(store, 101, content_id, "instagram", url,
                         lambda: {"analysis": analysis, "embedding_pending": True}, complete_analysis=complete)
            saves, matrix = build_index(load_user_saves(store, 101), model=model)
            candidates = retrieve_candidates("Чай с корицей", saves, matrix, model=model, root=root, user_id=101)
            assert candidates[0]["id"] == content_id
            assert load_user_saves(store, 202) == []
            print(f"{model}, {matrix.shape[1]} измерений, найден ожидаемый результат.")

    if args.live_embeddings:
        smoke()
    else:
        import numpy as np

        vector = np.zeros(768, dtype=np.float32)
        vector[0] = 1.0
        with patch.object(embedding_service, "_google_vector", return_value=(vector, {"api_calls": 0})):
            smoke()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
