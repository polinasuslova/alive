"""Embedding text, vector validation, exact-input cache and Gemini SDK adapter."""

import hashlib
import json
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from backend.processing.gemini_video import ExperimentError, sanitized_error
from backend.search.embeddings import MODEL_NAME


GEMINI_MODEL = "gemini-embedding-2"
GEMINI_TEXT_USD_PER_MILLION = 0.20
TARIFF_CHECKED_AT = "2026-12-23"
DIMENSIONS = {MODEL_NAME: 384, GEMINI_MODEL: 768}

def clean(value):
    return " ".join(value.split()) if isinstance(value, str) else ""


def document_text(analysis, enriched):
    original = analysis["search_text"]
    if not enriched:
        return original
    lines = []
    for field, label in (
        ("title", "Название"), ("category", "Категория"), ("search_text", "Описание"),
        ("mentioned_items", "Упомянутые объекты"), ("key_details", "Детали"), ("tags", "Теги"),
    ):
        value = analysis.get(field)
        if isinstance(value, list):
            rendered = "; ".join(dict.fromkeys(item for part in value if (item := clean(part))))
        else:
            rendered = clean(value)
        if rendered:
            lines.append(f"{label}: {rendered}")
    return "\n".join(lines)


def gemini_input(text, *, role, title=None):
    if role == "query":
        return f"task: search result | query: {text}"
    return f"title: {clean(title) or 'none'} | text: {text}"


def normalize(values, dimensions):
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (dimensions,) or not np.isfinite(vector).all():
        raise ValueError(f"Ожидался конечный вектор размерности {dimensions}")
    magnitude = np.linalg.norm(vector)
    if magnitude <= 0 or not np.isfinite(magnitude):
        raise ValueError("Невозможно нормализовать вектор")
    return (vector / magnitude).astype(np.float32)


@dataclass(frozen=True)
class VectorSpace:
    model: str
    dimensions: int


@dataclass(frozen=True)
class Embeddings:
    space: VectorSpace
    vectors: np.ndarray

    def scores(self, query):
        if self.space != query.space:
            raise ValueError("Несовместимые пространства embeddings")
        return (self.vectors @ query.vectors.T)[:, 0]


class EmbeddingCache:
    def __init__(self, path, *, version=1):
        self.path = path
        self.version = version

    def _key(self, space, role, formatted):
        key = json.dumps([self.version, space.model, space.dimensions, role, formatted], ensure_ascii=False)
        return self.path / (hashlib.sha256(key.encode()).hexdigest() + ".npy")

    def get(self, space, role, formatted):
        try:
            return normalize(np.load(self._key(space, role, formatted), allow_pickle=False), space.dimensions)
        except (OSError, ValueError, EOFError):
            return None

    def timestamp(self, space, role, formatted):
        try:
            stamp = self._key(space, role, formatted).stat().st_mtime
        except OSError:
            return None
        return datetime.fromtimestamp(stamp, timezone.utc).isoformat()

    def set(self, space, role, formatted, vector):
        self.path.mkdir(parents=True, exist_ok=True, mode=0o700)
        with tempfile.NamedTemporaryFile(dir=self.path, suffix=".npy", delete=False) as file:
            temporary = Path(file.name)
            try:
                np.save(file, vector, allow_pickle=False)
                file.close()
                temporary.replace(self._key(space, role, formatted))
            finally:
                file.close()
                temporary.unlink(missing_ok=True)


def embed_gemini(client, formatted, dimensions):
    try:
        # Send one independent text for each embedding.
        response = client.models.embed_content(
            model=GEMINI_MODEL, contents=formatted, config={"output_dimensionality": dimensions},
        )
    except Exception as error:
        raise sanitized_error(error, "embeddings") from None
    if not response.embeddings or len(response.embeddings) != 1:
        raise ExperimentError("unexpected_embedding_count", "embeddings")
    embedding, = response.embeddings
    statistics = getattr(embedding, "statistics", None)
    if getattr(statistics, "truncated", False):
        raise ExperimentError("embedding_input_truncated", "embeddings")
    token_count = getattr(statistics, "token_count", None)
    details = getattr(statistics, "tokens_details", None)
    if (type(token_count) is not int or token_count < 0) and details:
        counts = [getattr(item, "token_count", None) for item in details]
        if all(type(count) is int and count >= 0 for count in counts):
            token_count = sum(counts)
    if type(token_count) is not int or token_count < 0:
        token_count = None
    return normalize(embedding.values, dimensions), token_count
