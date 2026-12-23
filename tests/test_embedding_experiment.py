import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from backend.processing.gemini_video import ExperimentError
from backend.search.embedding_experiment import (
    GEMINI_MODEL, MODEL_NAME, EmbeddingCache, EmbeddingExperiment, Embeddings, VectorSpace,
    document_text, evaluate, gemini_input, normalize, query_metrics,
)
from backend.storage.saves import instagram_identity
from scripts.embedding_experiment import build_corpus, check_queries, yandex_rows
from test_gemini_experiment import APIError


REEL = "https://www.instagram.com/reel/Fixture/?x=1"
RID, _ = instagram_identity(REEL)
ANALYSIS = {"title": "Чай", "category": "Рецепт", "search_text": "Яблочный чай",
            "mentioned_items": ["яблоко", "яблоко"], "tags": ["осень"], "key_details": ["Сенча"]}


class EmbeddingTests(unittest.TestCase):
    def test_deterministic_text_and_asymmetric_instructions(self):
        self.assertEqual(document_text(ANALYSIS, False), "Яблочный чай")
        rich = document_text(ANALYSIS, True)
        self.assertEqual(rich, "Название: Чай\nКатегория: Рецепт\nОписание: Яблочный чай\n"
                               "Упомянутые объекты: яблоко\nДетали: Сенча\nТеги: осень")
        self.assertEqual(gemini_input("чай", role="query"), "task: search result | query: чай")
        self.assertEqual(gemini_input("чай", role="document"), "title: none | text: чай")

    def test_normalization_and_space_type_check(self):
        np.testing.assert_allclose(normalize([3, 4], 2), [0.6, 0.8])
        for wrong in ([0, 0], [1, float("nan")], [1]):
            with self.assertRaises(ValueError):
                normalize(wrong, 2)
        index = Embeddings(VectorSpace("one", 2), np.array([[1.0, 0.0]]))
        for space in (VectorSpace("two", 2), VectorSpace("one", 3)):
            with self.assertRaisesRegex(ValueError, "Несовместимые"):
                index.scores(Embeddings(space, np.array([[1.0, 0.0]])))

    def test_metrics_and_negative_query(self):
        scored = query_metrics(["wrong", "best", "okay"], {"best": 3, "okay": 1})
        self.assertEqual(scored["HitRate@1"], 0)
        self.assertEqual(scored["HitRate@3"], 1)
        self.assertEqual(scored["MRR@5"], 0.5)
        self.assertLess(scored["NDCG@5"], 1)
        self.assertIsNone(query_metrics(["wrong"], {}))
        self.assertIsNone(query_metrics(["wrong"], None))

    def test_gemini_sends_each_input_separately_and_caches_all_vectors(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = EmbeddingCache(Path(directory))
            client = Mock()
            result = SimpleNamespace(values=[2.0] + [0.0] * 767, statistics=SimpleNamespace(token_count=25))
            client.models.embed_content.return_value = SimpleNamespace(embeddings=[result])
            engine = EmbeddingExperiment(cache, gemini=client, sleep=lambda _: None)
            inputs = [("Текст A", "Название"), ("Текст B", "Название")]
            embedded = engine.embed(GEMINI_MODEL, inputs, role="document")
            self.assertEqual(embedded.vectors.shape, (2, 768))
            self.assertEqual(client.models.embed_content.call_count, 2)
            for call in client.models.embed_content.call_args_list:
                self.assertIsInstance(call.kwargs["contents"], str)
                self.assertEqual(call.kwargs["config"], {"output_dimensionality": 768})
            self.assertEqual(engine.metrics_since((0, 0, 0, 0, 0))["estimated_usd"], 0.00001)
            same = EmbeddingExperiment(cache)
            np.testing.assert_array_equal(same.embed(GEMINI_MODEL, inputs, role="document").vectors, embedded.vectors)
            self.assertEqual(same.cache_hits, 2)

    def test_bad_cardinality_quota_and_unknown_cost(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = EmbeddingCache(Path(directory))
            client = Mock()
            client.models.embed_content.return_value = SimpleNamespace(embeddings=[Mock(), Mock()])
            engine = EmbeddingExperiment(cache, gemini=client, sleep=lambda _: None, max_requests=1)
            with self.assertRaisesRegex(ExperimentError, "unexpected_embedding_count"):
                engine.embed(GEMINI_MODEL, [("тест", None)], role="query")
            self.assertIsNone(engine.metrics_since((0, 0, 0, 0, 0))["estimated_usd"])
            with self.assertRaisesRegex(ExperimentError, "request_budget_exhausted"):
                engine.embed(GEMINI_MODEL, [("тест", None)], role="query")
            client.models.embed_content.side_effect = APIError(429)
            with self.assertRaisesRegex(ExperimentError, "quota_or_rate_limit"):
                EmbeddingExperiment(cache, gemini=client).embed(GEMINI_MODEL, [("тест", None)], role="query")
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_corpus_resolves_duplicate_analysis_and_cloud_is_read_only(self):
        store = Mock()
        store.entries.return_value = ["old.json"]
        store.read.return_value = {"url": REEL, "analysis": ANALYSIS}
        old = list(yandex_rows(store, "app:/saves"))
        new = ("gemini/run/case.json", {"metrics": {"source_url": REEL}, "analysis": {**ANALYSIS, "title": "Новое"}})
        corpus = build_corpus([*old, new])
        self.assertEqual(len(corpus["documents"]), 1)
        self.assertEqual(corpus["documents"][0]["analysis"]["title"], "Новое")
        self.assertEqual(corpus["duplicates"][0]["excluded"], ["app:/saves/old.json"])
        store.create.assert_not_called()
        store.replace.assert_not_called()
        with self.assertRaises(ValueError):
            check_queries([{"id": "q", "query": "чай", "relevance": {"unknown": 3}}], corpus["documents"])

    def test_evaluate_returns_rankings_for_negative_and_unreviewed(self):
        rows = [{"id": RID, "analysis": ANALYSIS}]
        queries = [
            {"id": "p", "query": "чай", "relevance": {RID: 3}},
            {"id": "n", "query": "велосипед", "relevance": {}},
            {"id": "u", "query": "книга", "relevance": None},
        ]
        vector = [1.0] + [0.0] * 383
        with tempfile.TemporaryDirectory() as directory, patch(
            "backend.search.embedding_experiment.make_embedding", return_value=vector,
        ), patch("backend.search.embedding_experiment.make_query_embedding", return_value=vector):
            report = evaluate(EmbeddingExperiment(EmbeddingCache(Path(directory))), rows, queries, "A")
        self.assertEqual(report["vector_bytes"], 384 * 4)
        self.assertEqual(report["model"], MODEL_NAME)
        self.assertEqual(report["metrics"]["HitRate@1"], 1)
        self.assertEqual(report["positive_queries"], 1)
        self.assertEqual(report["negative_queries"], 1)
        self.assertEqual(report["unreviewed_queries"], 1)
        self.assertTrue(all(query["ranking"] for query in report["queries"]))
