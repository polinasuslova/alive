import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from backend.processing.gemini_quota import SharedGeminiQuota
from backend.processing.gemini_video import ExperimentError
from backend.search import embedding_service as service
from backend.search.embedding_core import EmbeddingCache, VectorSpace
from backend.search.search import build_index, retrieve_candidates
from backend.storage.saves import instagram_identity, load_user_saves, save_content
from backend.storage.yandex_storage import JsonStore
from scripts.migrate_embeddings import migrate, scoped_records


REEL = "https://www.instagram.com/reel/EmbeddingFixture/"
ID, _ = instagram_identity(REEL)
ANALYSIS = {"title": "Суп", "search_text": "Суп для холодного вечера.", "tags": ["зима"]}
GEMINI = service.GEMINI_MODEL
E5 = service.e5.MODEL_NAME
VECTOR = np.array([3.0, 4.0] + [0.0] * 766)


class EmbeddingServiceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        env = patch.dict(os.environ, {"GEMINI_API_KEY": "fixture"}, clear=True)
        self.addCleanup(env.stop)
        env.start()
        dotenv = patch.object(service, "load_dotenv")
        self.addCleanup(dotenv.stop)
        dotenv.start()

    def test_explicit_model_selection(self):
        self.assertEqual(service.selected_model(), GEMINI)
        with patch.dict(os.environ, {"ALIVE_EMBEDDING_MODEL": "e5"}):
            self.assertEqual(service.selected_model(), E5)
        with patch.dict(os.environ, {"ALIVE_EMBEDDING_MODEL": "other"}):
            with self.assertRaises(service.SearchEmbeddingError):
                service.selected_model()

    def test_normalized_document_and_query_use_exact_role_and_private_cache(self):
        client = Mock()
        item = SimpleNamespace(values=VECTOR, statistics=None)
        client.models.embed_content.return_value = SimpleNamespace(embeddings=[item])
        with patch.object(service, "create_client", return_value=client), patch.object(
            service.e5, "make_embedding", side_effect=AssertionError("E5"),
        ):
            first = service.complete_content({"analysis": ANALYSIS}, model=GEMINI, root=self.root, scope="user-101")
            cached = service.complete_content({"analysis": ANALYSIS}, model=GEMINI, root=self.root, scope="user-101")
            service.complete_content({"analysis": ANALYSIS}, model=GEMINI, root=self.root, scope="user-102")
            service.make_vector("Суп", model=GEMINI, role="query", root=self.root, scope="user-101")
        np.testing.assert_allclose(first["analysis"]["embedding"]["vector"][:2], [.6, .8])
        self.assertEqual(cached["embedding_metrics"]["api_calls"], 0)
        self.assertIsNone(first["embedding_metrics"]["input_tokens"])
        self.assertIsNone(first["embedding_metrics"]["estimated_usd"])
        self.assertEqual(client.models.embed_content.call_count, 3)
        requests = [call.kwargs for call in client.models.embed_content.call_args_list]
        self.assertIn("Название: Суп", requests[0]["contents"])
        self.assertEqual(requests[-1]["contents"], "task: search result | query: Суп")
        self.assertEqual(requests[0]["config"], {"output_dimensionality": 768})
        self.assertEqual(len(first["embedding_metadata"]["input_sha256"]), 64)

    def test_bad_vector_does_not_enter_cache(self):
        client = Mock()
        client.models.embed_content.return_value = SimpleNamespace(
            embeddings=[SimpleNamespace(values=[0.0] * 768, statistics=None)],
        )
        with patch.object(service, "create_client", return_value=client):
            with self.assertRaisesRegex(service.SearchEmbeddingError, "некорректный вектор"):
                service.make_vector("Суп", model=GEMINI, role="query", root=self.root)
        self.assertFalse((self.root / ".embedding-cache").exists())

    def test_temporary_errors_retry_only_once_and_quota_does_not_retry(self):
        client = Mock()
        for error, expected in ((ExperimentError("unavailable", "embeddings", 503), 2),
                                (ExperimentError("quota_or_rate_limit", "embeddings", 429), 1)):
            with self.subTest(error=error.reason), tempfile.TemporaryDirectory() as root:
                with patch.object(service, "create_client", return_value=client), patch.object(
                    service, "embed_gemini", side_effect=error,
                ) as request:
                    with self.assertRaises(service.SearchEmbeddingError):
                        service._google_vector("Суп", Path(root), sleep=lambda _: None)
                    self.assertEqual(request.call_count, expected)

    def test_index_rejects_mixed_or_stale_vectors_before_query(self):
        legacy = {"analysis": {**ANALYSIS, "embedding": {"model": E5, "vector": [1.0] + [0.0] * 383}}}
        cloud = service.complete_content({"analysis": ANALYSIS}, model=GEMINI, root=self.root, restored=(VECTOR, None))
        _, matrix = build_index([cloud], model=GEMINI)
        self.assertEqual(matrix.shape, (1, 768))
        with self.assertRaisesRegex(service.SearchEmbeddingError, "1 из 2"):
            build_index([cloud, legacy], model=GEMINI)
        with patch("backend.search.search.make_vector", side_effect=AssertionError):
            with self.assertRaisesRegex(service.SearchEmbeddingError, "несовместимые"):
                retrieve_candidates("Суп", [cloud], matrix, model=E5)
        cloud["analysis"]["tags"] = ["изменение"]
        self.assertIsNone(service.stored_vector(cloud, GEMINI))

    def test_project_quota_is_shared_across_models(self):
        with patch.dict(os.environ, {"ALIVE_GEMINI_PROJECT_RPM": "1"}):
            path = self.root / "shared.sqlite3"
            SharedGeminiQuota(path).reserve("video", 10, rpm=10, rpd=10, tpm=100)
            with self.assertRaisesRegex(ExperimentError, "local_project_limit"):
                SharedGeminiQuota(path).reserve(GEMINI, 1, rpm=100, rpd=1000, tpm=30000)

    def test_save_ownership_and_migration_backup_exact_cache_and_idempotence(self):
        store = JsonStore(local_root=self.root / "store")
        backup = JsonStore(local_root=self.root / "backup")
        legacy = {**ANALYSIS, "embedding": {"model": E5, "vector": [1.0] + [0.0] * 383}}
        save_content(store, 101, ID, "instagram", REEL, lambda: {"analysis": legacy, "analysis_metadata": {"v": 1}})
        before, = load_user_saves(store, 101)
        cache = self.root / "experiment"
        formatted, _, _ = service.prepared_input(GEMINI, ANALYSIS, role="document")
        EmbeddingCache(cache).set(VectorSpace(GEMINI, 768), "document", formatted, VECTOR)
        self.assertIsNone(service.experimental_vector(cache, {**ANALYSIS, "tags": ["changed"]}))
        paths = list(scoped_records(store, "public"))
        with patch.object(service, "_google_vector", side_effect=AssertionError("must reuse D")):
            plan = migrate(store, paths, experiment_cache=cache)
            self.assertEqual(plan["would_reuse_d"], 1)
            self.assertFalse(backup.local_root.exists())
            with patch.object(store, "replace", side_effect=OSError):
                interrupted = migrate(store, paths, apply=True, backup=backup, experiment_cache=cache)
            self.assertEqual(interrupted["storage_or_invalid_record"], 1)
            self.assertEqual(load_user_saves(store, 101), [before])
            resumed = migrate(store, paths, apply=True, backup=backup, experiment_cache=cache)
            self.assertEqual(resumed["reused_d"], 1)
            self.assertEqual(migrate(store, paths, apply=True, backup=backup)["already_current"], 1)
        after, = load_user_saves(store, 101)
        for key in ("url", "status", "saved_at", "analysis_metadata"):
            self.assertEqual(before[key], after[key])
        self.assertIsNotNone(service.stored_vector(after, E5))
        self.assertIsNotNone(service.stored_vector(after, GEMINI))
        self.assertEqual(load_user_saves(store, 202), [])
        self.assertEqual(len(backup.entries("app:/originals")), 1)

    def test_api_imports_do_not_load_local_ml(self):
        snippet = """
import sys
import frontend.mini_app
import scripts.reranking_experiment
assert not {'ollama', 'sentence_transformers', 'torch', 'mlx_whisper', 'pytesseract', 'cv2'} & sys.modules.keys()
"""
        subprocess.run([sys.executable, "-c", snippet], check=True)
