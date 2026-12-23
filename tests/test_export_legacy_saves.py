import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import requests

from backend.storage.yandex_storage import JsonStore
from scripts.embedding_experiment import local_setup, validate_review
from scripts.export_legacy_saves import ExportError, export_saves


class ExportTests(unittest.TestCase):
    def test_only_reads_direct_json_and_keeps_all_fields(self):
        original = {"analysis": {"embedding": [0.2], "search_text": "чай"}, "user_extra": "fixture"}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "legacy_saves"
            store = JsonStore(local_root=Path(directory), token="mock-token")
            replies = [
                Mock(status_code=200, **{"json.return_value": {"_embedded": {"items": [
                    {"type": "file", "name": "reel.JSON"},
                    {"type": "file", "name": "ignore.mp4"},
                    {"type": "dir", "name": "other.json"},
                ]}}}),
                Mock(status_code=200, **{"json.return_value": {"href": "https://example.test/download"}}),
            ]
            with patch.object(requests, "request", side_effect=replies) as api, patch.object(
                requests, "get", return_value=Mock(**{"json.return_value": original}),
            ) as download:
                self.assertEqual(export_saves(store, output), 1)
            self.assertEqual(
                [(call.args[0], call.kwargs["params"]["path"]) for call in api.call_args_list],
                [("GET", "app:/saves"), ("GET", "app:/saves/reel.JSON")],
            )
            self.assertNotIn("headers", download.call_args.kwargs)
            self.assertEqual(list(output.iterdir()), [output / "reel.JSON"])
            self.assertEqual(json.loads((output / "reel.JSON").read_text()), original)

    def test_failure_does_not_publish_partial_snapshot_or_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "legacy_saves"
            store = Mock(token="mock-token")
            store.entries.return_value = ["a.json", "b.json"]
            store.read.side_effect = [{"analysis": {}}, None]
            with self.assertRaises(ExportError):
                export_saves(store, output)
            self.assertFalse(output.exists())
            self.assertEqual(list(Path(directory).iterdir()), [])
            output.mkdir()
            marker = output / "a.json"
            marker.write_text("existing")
            store.reset_mock()
            with self.assertRaises(FileExistsError):
                export_saves(store, output)
            store.entries.assert_not_called()
            self.assertEqual(marker.read_text(), "existing")

    def test_missing_token_or_unexpected_path_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "legacy_saves"
            store = Mock(token=None)
            with self.assertRaises(ExportError):
                export_saves(store, output)
            store.entries.assert_not_called()
            store.token = "mock-token"
            store.entries.return_value = ["../other.json"]
            with self.assertRaises(ExportError):
                export_saves(store, output)
            store.read.assert_not_called()
            self.assertFalse(output.exists())

    def test_prepare_checks_counts_and_creates_review_material(self):
        reel = "https://www.instagram.com/reel/Fixture/"
        data = {"url": reel, "analysis": {"search_text": "Осенний чай", "title": "Чай"}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            legacy = root / "legacy"
            legacy.mkdir()
            (legacy / "old.JSON").write_text(json.dumps(data))
            gemini = root / "gemini"
            gemini.mkdir()
            (gemini / "case.json").write_text(json.dumps(data))
            output = root / "dataset" / "corpus.json"
            args = SimpleNamespace(legacy_dir=[legacy], gemini_dir=[gemini], yandex_folder=None,
                                   output=output, expect_legacy=2, expect_gemini=1)
            with self.assertRaisesRegex(ValueError, "ожидалось"):
                local_setup(args)
            self.assertFalse(output.exists())
            args.expect_legacy = 1
            self.assertEqual(local_setup(args), 0)
            manifest = json.loads(output.read_text())
            self.assertEqual(len(manifest["documents"]), 1)
            self.assertEqual(manifest["documents"][0]["origin"], "gemini")
            self.assertIn("Осенний чай", output.with_name("review.md").read_text())
            review = SimpleNamespace(corpus=output, judgments=output.with_name("judgments.draft.json"))
            self.assertEqual(validate_review(review), 1)
            review.judgments = output.with_name("judgments.json")
            review.judgments.write_text(json.dumps([
                {"id": "q", "query": "чай", "relevance": {manifest["documents"][0]["id"]: 3}},
            ]))
            self.assertEqual(validate_review(review), 0)
