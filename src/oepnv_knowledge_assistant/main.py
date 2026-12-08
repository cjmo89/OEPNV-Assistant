import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from . import embeddings, ingestion


def main() -> None:

    load_dotenv()
    client = OpenAI()
    embedding_model = os.environ["EMBEDDING_MODEL"]
    file_name = "data/gtfs_schedule_reference.md"

    document = ingestion.load_document(Path(file_name))
    chunks = ingestion.chunk_document(document, file_name)
    document_embeddings = embeddings.embed_texts(
        client, embedding_model, [chunk.text for chunk in chunks]
    )
    try:
        while question := input("Enter your query: ").strip():
            answer_chunks = embeddings.search(
                question, chunks, document_embeddings, client, embedding_model
            )
            for rank, (chunk, score) in enumerate(answer_chunks, start=1):
                print(f"\n--- Result {rank} | Similarity: {score:.4f} ---\n")
                print(chunk.text)
    except EOFError, KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
