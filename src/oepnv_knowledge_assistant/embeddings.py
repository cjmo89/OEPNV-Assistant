import math

import numpy as np
from openai import OpenAI


def embed_texts(client: OpenAI, model: str, texts: list[str]) -> np.ndarray:
    response = client.embeddings.create(model=model, input=texts)
    m = np.array([data.embedding for data in response.data])
    return np.squeeze(m)


def cosine_similarity(query: np.ndarray, documents: np.ndarray) -> np.ndarray:
    numerator = query.dot(documents.T)
    l2_query = math.sqrt(sum(v**2 for v in query))
    l2_docs = np.linalg.norm(documents, axis=1)
    denominator = l2_query * l2_docs
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=float),
        where=denominator != 0,
    )


def search(
    query: str,
    documents: list[str],
    document_embeddings: np.ndarray,
    client: OpenAI,
    model: str,
    top_k: int = 3,
) -> list[tuple[str, float]]:
    query_embeddings = embed_texts(client, model, [query])
    similarity_scores = cosine_similarity(query_embeddings, document_embeddings)
    top_match_indices = np.argsort(similarity_scores)[:top_k]
    return [(documents[i], similarity_scores[i]) for i in top_match_indices]
