"""Versioned embeddings for Alive saves and search."""

import hashlib
import os
import re
import time
from datetime import datetime, timezone
from types import SimpleNamespace

from dotenv import load_dotenv

from backend.processing.gemini_quota import SharedGeminiQuota
from backend.processing.gemini_video import ExperimentError, HttpCounter, create_client
from backend.search import embeddings as e5
from backend.search.embedding_core import (
    DIMENSIONS, GEMINI_MODEL, GEMINI_TEXT_USD_PER_MILLION, TARIFF_CHECKED_AT,
    EmbeddingCache, VectorSpace, document_text, embed_gemini, gemini_input, normalize,
)
from backend.storage.saves import content_lock
from backend.storage.yandex_storage import ENV_FILE, LOCAL_RESULTS_DIR


TEXT_VERSION = "enriched-v1"
INSTRUCTION_VERSION = "search-result-v1"


class SearchEmbeddingError(RuntimeError):
    """Safe message for search callers."""


def selected_model():
    load_dotenv(ENV_FILE)
    choice = os.environ.get("ALIVE_EMBEDDING_MODEL", GEMINI_MODEL).lower()
    if choice in {"e5", e5.MODEL_NAME}:
        return e5.MODEL_NAME
    if choice == GEMINI_MODEL:
        return GEMINI_MODEL
    raise SearchEmbeddingError("Некорректная настройка ALIVE_EMBEDDING_MODEL.")


def prepared_input(model, analysis_or_query, *, role):
    if role not in {"query", "document"} or model not in DIMENSIONS:
        raise ValueError("Неизвестная модель или роль embedding.")
    if model == GEMINI_MODEL:
        if role == "document":
            analysis = analysis_or_query
            formatted = gemini_input(document_text(analysis, True), role=role, title=analysis.get("title"))
        else:
            formatted = gemini_input(analysis_or_query, role=role)
        text_version = TEXT_VERSION if role == "document" else "query-v1"
        return formatted, text_version, INSTRUCTION_VERSION
    if role == "document":
        return "passage: " + analysis_or_query["search_text"], "search-text-v1", "e5-prefix-v1"
    return "query: " + analysis_or_query, "query-v1", "e5-prefix-v1"


def embedding_identity(model, source, *, role="document"):
    formatted, text_version, instructions = prepared_input(model, source, role=role)
    return {
        "provider": "google" if model == GEMINI_MODEL else "local",
        "model": model,
        "dimensions": DIMENSIONS[model],
        "text_version": text_version,
        "instruction_version": instructions,
        "normalization": "l2",
        "input_sha256": hashlib.sha256(formatted.encode()).hexdigest(),
    }


def stored_vector(save, model):
    analysis = save.get("analysis") or {}
    options = [
        (analysis.get("embedding") or {}, save.get("embedding_metadata")),
        ((save.get("embedding_alternates") or {}).get(model) or {}, None),
    ]
    for embedding, metadata in options:
        if embedding.get("model") != model:
            continue
        if model == GEMINI_MODEL:
            if not isinstance(analysis.get("search_text"), str):
                continue
            if not isinstance(metadata, dict) or not all(
                metadata.get(key) == value for key, value in embedding_identity(model, analysis).items()
            ):
                continue
        try:
            return normalize(embedding.get("vector"), DIMENSIONS[model])
        except (ValueError, TypeError):
            continue
    return None


def experimental_vector(cache_dir, analysis):
    """Read the frozen v1 experiment key, which includes the exact document prompt."""
    formatted, text_version, instruction_version = prepared_input(GEMINI_MODEL, analysis, role="document")
    if (text_version, instruction_version) != ("enriched-v1", "search-result-v1"):
        return None
    cache = EmbeddingCache(cache_dir)
    space = VectorSpace(GEMINI_MODEL, DIMENSIONS[GEMINI_MODEL])
    vector = cache.get(space, "document", formatted)
    if vector is not None:
        return vector, cache.timestamp(space, "document", formatted)
    return None


def _google_vector(formatted, root, *, sleep=time.sleep):
    load_dotenv(ENV_FILE)
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SearchEmbeddingError("Для поиска нужен GEMINI_API_KEY.")
    limits = {
        unit.lower(): int(os.environ.get(f"ALIVE_EMBEDDING_{unit}", default))
        for unit, default in (("RPM", "100"), ("TPM", "30000"), ("RPD", "1000"))
    }
    if min(limits.values()) < 1:
        raise SearchEmbeddingError("Лимиты embeddings должны быть положительными.")
    quota = SharedGeminiQuota(root / ".gemini-quota.sqlite3")
    client = create_client(key, 60, HttpCounter())
    try:
        for attempt in range(2):
            try:
                # A UTF-8 byte budget is conservative for text; absent usage keeps the reservation.
                quota.reserve(GEMINI_MODEL, len(formatted.encode()) + 16, **limits)
                values, tokens = embed_gemini(client, formatted, DIMENSIONS[GEMINI_MODEL])
                unknown = attempt + int(tokens is None)
                cost = tokens * GEMINI_TEXT_USD_PER_MILLION / 1e6 if not unknown else None
                return values, {"input_tokens": tokens, "api_calls": attempt + 1,
                                "calls_without_token_count": unknown, "estimated_usd": cost,
                                "tariff_verified_at": TARIFF_CHECKED_AT}
            except ExperimentError as error:
                if error.status == 429:
                    quota.pause(GEMINI_MODEL, 60)
                if error.status == 429 or error.reason.startswith("local_"):
                    raise SearchEmbeddingError("Лимит embeddings исчерпан. Попробуйте позже.") from None
                if attempt == 0 and (error.status == 503 or error.reason == "timeout"):
                    sleep(1)
                    continue
                raise SearchEmbeddingError("Gemini не смог построить вектор. Попробуйте позже.") from None
            except (TypeError, ValueError):
                raise SearchEmbeddingError("Получен некорректный вектор embeddings.") from None
    finally:
        client.close()


def make_vector(source, *, model, role, root=LOCAL_RESULTS_DIR, scope="public"):
    formatted, text_version, instructions = prepared_input(model, source, role=role)
    dim = DIMENSIONS[model]
    if model == e5.MODEL_NAME:
        values = e5.make_embedding(source["search_text"]) if role == "document" else e5.make_query_embedding(source)
        return normalize(values, dim), None
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", scope):
        raise SearchEmbeddingError("Некорректная область кэша embeddings.")
    cache = EmbeddingCache(root / ".embedding-cache" / scope, version=[text_version, instructions])
    space = VectorSpace(model, dim)
    identity = hashlib.sha256(formatted.encode()).hexdigest()
    with content_lock(SimpleNamespace(local_root=root), f"embedding:{scope}:{role}:{identity}"):
        cached = cache.get(space, role, formatted)
        if cached is not None:
            return cached, {"api_calls": 0, "input_tokens": None, "estimated_usd": None, "source": "cache",
                            "cache_written_at": cache.timestamp(space, role, formatted)}
        vector, usage = _google_vector(formatted, root)
        cache.set(space, role, formatted, vector)
        return vector, usage


def complete_content(content, *, model, root, scope="public", restored=None):
    analysis = content["analysis"]
    if restored is None:
        vector, usage = make_vector(analysis, model=model, role="document", root=root, scope=scope)
    else:
        values, cached_at = restored
        vector = normalize(values, DIMENSIONS[model])
        usage = {"api_calls": 0, "source": "experiment_d", "input_tokens": None, "estimated_usd": None,
                 "cache_written_at": cached_at}
    metadata = embedding_identity(model, analysis)
    if usage and usage.get("source") in {"cache", "experiment_d"}:
        metadata.update(embedded_at=usage.get("cache_written_at"), timestamp_source="cache_file_mtime")
    else:
        metadata.update(embedded_at=datetime.now(timezone.utc).isoformat(), timestamp_source="runtime")
    complete = {**content, "analysis": {**analysis, "embedding": {"model": model, "vector": vector.tolist()}},
                "embedding_metadata": metadata}
    if usage is not None:
        complete["embedding_metrics"] = usage
    complete.pop("embedding_pending", None)
    return complete
