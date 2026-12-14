import numpy as np
import psycopg

from oepnv_knowledge_assistant.ingestion import Chunk


def store_chunks(
    conn: psycopg.Connection,
    chunks: list[Chunk],
    embeddings: np.ndarray,
) -> None:

    insert_sql = """
    INSERT INTO chunks (
        id,
        text,
        source,
        start_index,
        end_index,
        embedding
    )
    VALUES (%s, %s, %s, %s, %s, %s);
    """
    delete_sql = "DELETE FROM chunks;"

    rows = [
        (
            chunk.id,
            chunk.text,
            chunk.source,
            chunk.start_index,
            chunk.end_index,
            embedding,
        )
        for chunk, embedding in zip(chunks, embeddings, strict=True)
    ]
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(delete_sql)
        if rows:
            cur.executemany(insert_sql, rows)


def search_chunks(
    conn: psycopg.Connection,
    query_embedding: np.ndarray,
    top_k: int = 3,
) -> list[tuple[Chunk, float]]:
    sql = """
        SELECT id, text, source, start_index, end_index,
        1 - (embedding <=> %s) AS similarity
        FROM chunks
        ORDER BY embedding <=> %s
        LIMIT %s;
    """
    with conn.cursor() as cur:
        cur.execute(sql, (query_embedding, query_embedding, top_k))
        rows = cur.fetchall()
    return [
        (Chunk(id, text, source, start_index, end_index), float(similarity))
        for id, text, source, start_index, end_index, similarity in rows
    ]


def search_chunks_lexical(
    conn: psycopg.Connection,
    question: str,
    top_k: int = 10,
) -> list[tuple[Chunk, float]]:
    sql = """
        SELECT 
            c.id, 
            c.text, 
            c.source, 
            c.start_index, 
            c.end_index,
            ts_rank_cd(c.text_search, query) AS rank
        FROM 
            chunks c,
            to_tsquery(
                'english',
                replace(
                    plainto_tsquery('english', %s)::text,
                    ' & ',
                    ' | '
                )
            ) AS query
        WHERE 
            c.text_search @@ query
        ORDER BY 
            rank DESC
        LIMIT %s;
    """
    with conn.cursor() as cur:
        cur.execute(sql, (question, top_k))
        rows = cur.fetchall()
    return [
        (Chunk(id, text, source, start_index, end_index), float(score))
        for id, text, source, start_index, end_index, score in rows
    ]
