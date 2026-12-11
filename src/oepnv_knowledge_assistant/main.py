import argparse
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from openai import OpenAI
from pgvector.psycopg import register_vector

from oepnv_knowledge_assistant.rag import generate_answer

from . import database, embeddings, ingestion


def main() -> None:
    args = parse_args()
    load_dotenv()
    client = OpenAI()
    embedding_model = os.environ["EMBEDDING_MODEL"]
    model = os.environ["OPENAI_MODEL"]
    file_name = "data/gtfs_schedule_reference.md"
    with psycopg.connect(
        os.environ["DATABASE_URL"],
        autocommit=True,
    ) as conn:
        register_vector(conn)
        if args.ingest:
            document = ingestion.load_document(Path(file_name))
            chunks = ingestion.chunk_document(document, file_name)
            document_embeddings = embeddings.embed_texts(
                client, embedding_model, [chunk.text for chunk in chunks]
            )
            database.store_chunks(conn, chunks, document_embeddings)
        else:
            try:
                while question := input("Enter your query: ").strip():
                    query_embedding = embeddings.embed_texts(
                        client, embedding_model, [question]
                    )[0]
                    context_chunks = database.search_chunks(
                        conn,
                        query_embedding,
                    )
                    answer = generate_answer(client, model, question, context_chunks)
                    print(answer)
            except EOFError, KeyboardInterrupt:
                print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Public transport knowledge assistant")
    parser.add_argument(
        "--ingest", action="store_true", help="Trigger document ingestion"
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
