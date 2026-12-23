"""Offline evaluation of independent embedding spaces, with an experimental cache."""

import math
import time

import numpy as np

from backend.processing.gemini_video import ExperimentError
from backend.search.embedding_core import (
    DIMENSIONS, GEMINI_MODEL, GEMINI_TEXT_USD_PER_MILLION, TARIFF_CHECKED_AT,
    EmbeddingCache, Embeddings, VectorSpace, document_text, embed_gemini, gemini_input, normalize,
)
from backend.search.embeddings import MODEL_NAME, make_embedding, make_query_embedding


CONFIGURATIONS = {
    "A": (MODEL_NAME, False), "B": (MODEL_NAME, True),
    "C": (GEMINI_MODEL, False), "D": (GEMINI_MODEL, True),
}


class EmbeddingExperiment:
    def __init__(self, cache, *, gemini=None, max_requests=100, rpm=10, sleep=time.sleep, clock=time.perf_counter):
        self.cache = cache
        self.gemini = gemini
        self.max_requests = max_requests
        self.rpm = rpm
        self.sleep = sleep
        self.clock = clock
        self.calls = 0
        self.tokens = 0
        self.unknown_usage = 0
        self.cache_hits = 0
        self.last_request = None
        self.truncated = 0

    def snapshot(self):
        return self.calls, self.tokens, self.unknown_usage, self.cache_hits, self.truncated

    def metrics_since(self, before):
        calls, tokens, unknown, hits, truncated = (now - old for now, old in zip(self.snapshot(), before))
        return {
            "api_calls": calls, "reported_input_tokens": tokens, "calls_without_token_count": unknown,
            "cache_hits": hits, "truncated_documents_or_queries": truncated,
            "estimated_usd": round(tokens * GEMINI_TEXT_USD_PER_MILLION / 1_000_000, 10) if not unknown else None,
            "tariff_verified_at": TARIFF_CHECKED_AT,
        }

    def _embed_gemini(self, formatted, dimensions):
        if self.gemini is None:
            raise ExperimentError("missing_gemini_client", "embeddings")
        if self.calls >= self.max_requests:
            raise ExperimentError("request_budget_exhausted", "embeddings")
        if self.last_request is not None:
            delay = 60 / self.rpm - (self.clock() - self.last_request)
            if delay > 0:
                self.sleep(delay)
        self.last_request = self.clock()
        self.calls += 1
        self.unknown_usage += 1
        try:
            values, tokens = embed_gemini(self.gemini, formatted, dimensions)
        except ExperimentError as error:
            if error.reason == "embedding_input_truncated":
                self.truncated += 1
            raise
        if tokens is not None:
            self.unknown_usage -= 1
            self.tokens += tokens
        return values

    def embed(self, model, records, *, role):
        if role not in {"document", "query"}:
            raise ValueError("Некорректная роль embedding")
        space = VectorSpace(model, DIMENSIONS[model])
        vectors = []
        for text, title in records:
            formatted = gemini_input(text, role=role, title=title) if model == GEMINI_MODEL else text
            vector = self.cache.get(space, role, formatted)
            if vector is None:
                if model == GEMINI_MODEL:
                    values = self._embed_gemini(formatted, space.dimensions)
                else:
                    values = make_query_embedding(text) if role == "query" else make_embedding(text)
                vector = normalize(values, space.dimensions)
                self.cache.set(space, role, formatted, vector)
            else:
                self.cache_hits += 1
            vectors.append(vector)
        return Embeddings(space, np.stack(vectors))


def query_metrics(ranked, relevant):
    if not relevant:
        return None
    grades = [relevant.get(content_id, 0) for content_id in ranked[:5]]
    best = next((index for index, value in enumerate(grades, start=1) if value > 0), None)

    def dcg(values):
        return sum((2 ** grade - 1) / math.log2(index + 2) for index, grade in enumerate(values))

    result = {f"HitRate@{k}": int(any(grade > 0 for grade in grades[:k])) for k in (1, 3, 5)}
    return {**result, "MRR@5": 1 / best if best else 0,
            "NDCG@5": dcg(grades) / dcg(sorted(relevant.values(), reverse=True)[:5])}


def evaluate(engine, corpus, queries, configuration):
    model, enriched = CONFIGURATIONS[configuration]
    starting = engine.snapshot()
    before = engine.clock()
    if model == GEMINI_MODEL:
        # Keep the title instruction identical in C and D; only the document text changes.
        records = [(document_text(doc["analysis"], enriched), doc["analysis"].get("title")) for doc in corpus]
    else:
        records = [(document_text(doc["analysis"], enriched), None) for doc in corpus]
    documents = engine.embed(model, records, role="document")
    index_seconds = engine.clock() - before
    index_metrics = engine.metrics_since(starting)
    ranked_queries = []
    for query in queries:
        started = engine.clock()
        query_vector = engine.embed(model, [(query["query"], None)], role="query")
        query_embedding_seconds = engine.clock() - started
        scores = documents.scores(query_vector)
        order = np.argsort(-scores, kind="stable")
        ranking = [{"id": corpus[index]["id"], "score": float(scores[index])} for index in order]
        ranked_queries.append({
            **query, "ranking": ranking, "query_seconds": engine.clock() - started,
            "query_embedding_seconds": query_embedding_seconds,
            "metrics": query_metrics([item["id"] for item in ranking], query["relevance"]),
        })
    measured = [query["metrics"] for query in ranked_queries if query["metrics"] is not None]
    return {
        "configuration": configuration, "model": model, "dimension": DIMENSIONS[model], "enriched": enriched,
        "index_seconds": index_seconds, "vector_bytes": documents.vectors.nbytes,
        "bytes_per_vector": documents.vectors.dtype.itemsize * DIMENSIONS[model],
        "index_usage": index_metrics, "usage": engine.metrics_since(starting),
        "positive_queries": len(measured),
        "negative_queries": sum(query["relevance"] == {} for query in ranked_queries),
        "unreviewed_queries": sum(query["relevance"] is None for query in ranked_queries),
        "metrics": ({key: sum(item[key] for item in measured) / len(measured) for key in measured[0]}
                    if measured else None),
        "mean_query_seconds": sum(query["query_seconds"] for query in ranked_queries) / len(ranked_queries),
        "queries": ranked_queries,
    }
