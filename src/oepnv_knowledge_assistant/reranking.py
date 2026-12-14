from sentence_transformers import CrossEncoder

from oepnv_knowledge_assistant.ingestion import Chunk


def rerank_chunks(
    model: CrossEncoder,
    question: str,
    chunks: list[tuple[Chunk, float]],
    top_k: int = 3,
) -> list[tuple[Chunk, float]]:
    if not chunks:
        return []
    pairs = [(question, doc.text) for doc, _ in chunks]
    logits = model.predict(pairs)
    # reverse order so highest scoring chunks come first
    indices = logits.argsort()[::-1][:top_k]
    return [(chunks[i][0], float(logits[i])) for i in indices]
