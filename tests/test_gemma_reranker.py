import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from backend.processing.gemini_video import ExperimentError
from backend.search.gemma_reranker import MODEL, GemmaReranker, parse_reply, prompt_input, selected_results
from scripts.embedding_experiment import write_json
from scripts.reranking_experiment import evaluate_run, load_run, metrics


def response(grades):
    return json.dumps({"results": [
        {"id": f"candidate_{index:02d}", "relevance": grade, "reason": "Причина."}
        for index, grade in enumerate(grades, 1)
    ]})


class GemmaTests(unittest.TestCase):
    def test_prompt_whitelists_content_and_excludes_scores_and_private_metadata(self):
        payload, ids = prompt_input("Ужин", [{
            "id": "secret-id", "analysis": {"search_text": "Суп app:/users/202/private_content/a.json", "tags": ["еда"],
                                          "transcript": "secret", "embedding": [1], "summary": "Рецепт"},
            "score": .99, "user_id": 202,
        }])
        self.assertEqual(ids, {"candidate_01": "secret-id"})
        row, = json.loads(payload)["candidates"]
        self.assertEqual(row["summary"], "Рецепт")
        for value in ("private_content", "secret", "0.99", "user_id", "embedding"):
            self.assertNotIn(value, payload)

    def test_validation_rejects_duplicates_unknown_ids_wrong_types_and_malformed_json(self):
        ids = {"candidate_01": "one", "candidate_02": "two"}
        valid = response([1, 3])
        for bad in (valid.replace("candidate_02", "candidate_01"), valid.replace("candidate_02", "candidate_99"),
                    valid.replace('"relevance": 1', '"relevance": true'), response([1, 4]), response([1]), "{"):
            with self.assertRaisesRegex(ExperimentError, "invalid_gemma_reply"):
                parse_reply(bad, ids)

    def test_empty_and_sorted_top_five(self):
        self.assertEqual(parse_reply(response([]), {})["results"], [])
        ids = {f"candidate_{i:02d}": str(i) for i in range(1, 8)}
        scores = parse_reply(response([1, 3, 0, 2, 2, 3, 1]), ids)
        self.assertEqual(selected_results(scores, ids, 1), ["2", "6", "4", "5", "1"])
        self.assertEqual(selected_results(scores, ids, 2), ["2", "6", "4", "5"])
        self.assertEqual(selected_results(parse_reply(response([0] * 7), ids), ids, 1), [])

    def test_one_controlled_retry_and_generation_config(self):
        client = Mock()
        client.models.generate_content.side_effect = [SimpleNamespace(text="{"), SimpleNamespace(text=response([3]))]
        attempts = []
        engine = GemmaReranker(client, max_requests=2, rpm=5, sleep=lambda _: None)
        self.assertEqual(engine.assess("{}", {"candidate_01": "a"}, attempts)["results"][0]["relevance"], 3)
        self.assertEqual(client.models.generate_content.call_count, 2)
        self.assertEqual(client.models.generate_content.call_args.kwargs["model"], MODEL)
        self.assertNotIn("response_schema", client.models.generate_content.call_args.kwargs["config"])
        self.assertEqual(attempts[0]["error"]["reason"], "invalid_gemma_reply")

    def test_metrics_use_independent_ground_truth_and_keep_negative_queries(self):
        records = [
            {"relevance": {"a": 3}, "strategies": {"R3": ["a", "b"]}},
            {"relevance": {}, "strategies": {"R3": []}},
            {"relevance": {}, "strategies": {"R3": ["b"]}},
        ]
        report = metrics(records, "R3")
        self.assertAlmostEqual(report["Precision@5"], 1 / 15)
        self.assertAlmostEqual(report["precision_returned_micro"], 1 / 3)
        self.assertEqual(report["correct_negative_rejection"], .5)
        self.assertEqual(report["irrelevant_returned"], 2)

    def test_eval_r2_r3_share_response_saved_cache_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input"
            queries = [{"id": "q", "query": "суп", "category": "рецепт", "relevance": {"a": 3}}]
            write_json(source / "corpus.json", {"documents": [{"id": "a", "analysis": {"search_text": "Суп"}},
                                                             {"id": "b", "analysis": {"search_text": "Кино"}}]})
            write_json(source / "judgments.json", queries)
            write_json(source / "summary.json", {"completed": [{"configuration": "D"}], "error": None})
            ranking = [{"id": "a", "score": .72}, {"id": "b", "score": .61}]
            report = {"configuration": "D", "enriched": True, "model": "gemini-embedding-2", "dimension": 768,
                      "queries": [{**queries[0], "ranking": ranking}]}
            write_json(source / "D.json", report)
            client = Mock()
            client.models.generate_content.return_value = SimpleNamespace(text=response([3, 1]))
            engine = GemmaReranker(client, max_requests=1, rpm=5)
            first = evaluate_run(source, root / "run", root / "cache", engine)
            cached = evaluate_run(source, root / "cached", root / "cache", use_cache=True)
            client.models.generate_content.assert_called_once()
            self.assertEqual(first["metrics"]["R2"]["irrelevant_returned"], 1)
            self.assertEqual(first["metrics"]["R3"]["irrelevant_returned"], 0)
            self.assertEqual(cached["usage"]["api_calls"], 0)
            report["queries"][0]["query"] = "другой"
            write_json(source / "D.json", report)
            with self.assertRaises(ValueError):
                load_run(source)
