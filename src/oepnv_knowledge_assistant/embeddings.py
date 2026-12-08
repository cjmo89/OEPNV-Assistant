import numpy as np
from openai import OpenAI

from oepnv_knowledge_assistant.ingestion import Chunk


def embed_texts(client: OpenAI, model: str, texts: list[str]) -> np.ndarray:
    response = client.embeddings.create(model=model, input=texts)
    return np.array([data.embedding for data in response.data])


def cosine_similarity(query: np.ndarray, documents: np.ndarray) -> np.ndarray:
    numerator = query.dot(documents.T)
    l2_query = np.linalg.norm(query)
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
    chunks: list[Chunk],
    document_embeddings: np.ndarray,
    client: OpenAI,
    model: str,
    top_k: int = 3,
) -> list[tuple[Chunk, float]]:
    query_embeddings = embed_texts(client, model, [query])[0]
    similarity_scores = cosine_similarity(query_embeddings, document_embeddings)
    top_match_indices = np.argsort(-similarity_scores)[
        :top_k
    ]  # sort in descending order
    return [(chunks[i], float(similarity_scores[i])) for i in top_match_indices]
