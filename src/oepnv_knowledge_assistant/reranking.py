from sentence_transformers import CrossEncoder

from oepnv_knowledge_assistant.ingestion import Chunk


def rerank_chunks(
    model: CrossEncoder,
    question: str,
    chunks: list[tuple[Chunk, float]],
    top_k: int = 3,
) -> list[tuple[Chunk, float]]:
    pairs = [(question, doc.text) for doc, _ in chunks]
    logits = model.predict(pairs)
    # reverse order so highest scoring chunks come first
    top_chunks = [chunk for chunk, _ in [chunks[i] for i in logits.argsort()]][::-1]
    return [(chunk, float(logit)) for chunk, logit in zip(top_chunks[:top_k], logits)]
