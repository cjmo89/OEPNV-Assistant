import argparse
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from openai import OpenAI
from pgvector.psycopg import register_vector
from sentence_transformers import CrossEncoder

from oepnv_knowledge_assistant.ingestion import Chunk
from oepnv_knowledge_assistant.rag import generate_answer
from oepnv_knowledge_assistant.reranking import rerank_chunks

from . import database, embeddings, ingestion, retrieval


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
            reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
            try:
                while question := input("Enter your query: ").strip():
                    if args.retrieval == "dense":
                        context = dense_retrieval(
                            client, embedding_model, question, conn
                        )
                    elif args.retrieval == "hybrid":
                        context = hybrid_retrieval(
                            client, embedding_model, question, conn
                        )
                    else:
                        context = reranked_retrieval(
                            client, embedding_model, reranker, question, conn
                        )
                    answer = generate_answer(client, model, question, context)
                    print(answer)

            except EOFError, KeyboardInterrupt:
                print()


def dense_retrieval(
    client: OpenAI,
    embedding_model: str,
    question: str,
    conn: psycopg.Connection,
    top_k: int = 3,
) -> list[tuple[Chunk, float]]:
    query_embedding = embeddings.embed_texts(client, embedding_model, [question])[0]
    context_chunks = database.search_chunks(conn, query_embedding, top_k)
    chunk_ids = [chunk.id for chunk, _ in context_chunks]
    print("Dense retrieval returned: ", chunk_ids)
    return context_chunks


def hybrid_retrieval(
    client: OpenAI,
    embedding_model: str,
    question: str,
    conn: psycopg.Connection,
    top_k: int = 3,
) -> list[tuple[Chunk, float]]:
    dense_context_chunks = dense_retrieval(
        client, embedding_model, question, conn, top_k=10
    )
    lexical_context_chunks = database.search_chunks_lexical(conn, question)
    chunk_ids = [chunk.id for chunk, _ in lexical_context_chunks]
    print("Lexical retrieval returned: ", chunk_ids)
    ranked_context = retrieval.reciprocal_rank_fusion(
        [dense_context_chunks, lexical_context_chunks], top_k=top_k
    )
    chunk_ids = [chunk.id for chunk, _ in ranked_context]
    print("RRF returned: ", chunk_ids)
    return ranked_context


def reranked_retrieval(
    client: OpenAI,
    embedding_model: str,
    crossencoder_model: CrossEncoder,
    question: str,
    conn: psycopg.Connection,
) -> list[tuple[Chunk, float]]:
    top_10_chunks = hybrid_retrieval(client, embedding_model, question, conn, 10)
    cross_encoded_context = rerank_chunks(crossencoder_model, question, top_10_chunks)
    chunk_ids = [chunk.id for chunk, _ in cross_encoded_context]
    print("Reranked chunks: ", chunk_ids)
    return cross_encoded_context


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Public transport knowledge assistant")
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Trigger document ingestion",
    )
    parser.add_argument(
        "--retrieval",
        choices=["dense", "hybrid", "rerank"],
        default="rerank",
        help="Choose the retrieval method",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
