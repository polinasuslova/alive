from functools import cache

MODEL_NAME = "intfloat/multilingual-e5-small"

@cache
def _get_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


def make_embedding(search_text: str) -> list[float]:
    embedding = _get_model().encode(
        "passage: " + search_text,
        normalize_embeddings=True,
    )

    return embedding.tolist()


def make_query_embedding(query: str) -> list[float]:
    embedding = _get_model().encode(
        "query: " + query,
        normalize_embeddings=True,
    )

    return embedding.tolist()
