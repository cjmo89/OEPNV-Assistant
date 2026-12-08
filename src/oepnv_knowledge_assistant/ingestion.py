from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    id: int
    text: str
    source: str
    start_index: int
    end_index: int


def load_document(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as file:
        return file.read()


def chunk_document(
    text: str,
    source: str,
    chunk_size: int = 1500,
    overlap: int = 200,
) -> list[Chunk]:
    if overlap < 0 or chunk_size <= overlap:
        raise ValueError("Must have 0 <= overlap < chunk_size")
    chunks = []
    stride = chunk_size - overlap
    for chunk_id, i in enumerate(range(0, len(text), stride)):
        chunks.append(
            Chunk(
                chunk_id,
                text[i : i + chunk_size],
                source,
                i,
                min(i + chunk_size, len(text)),
            )
        )
        if i + chunk_size >= len(text):
            break
    return chunks
