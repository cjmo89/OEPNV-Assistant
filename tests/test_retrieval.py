import pytest

from oepnv_knowledge_assistant.ingestion import Chunk
from oepnv_knowledge_assistant.retrieval import reciprocal_rank_fusion


def make_chunk(chunk_id: int) -> Chunk:
    return Chunk(
        id=chunk_id,
        text=f"chunk {chunk_id}",
        source="test",
        start_index=0,
        end_index=1,
    )


def test_fuses_score_for_chunk_in_both_rankings():
    shared = make_chunk(1)
    first_only = make_chunk(2)
    second_only = make_chunk(3)

    results = reciprocal_rank_fusion(
        [[(first_only, 0.9), (shared, 0.8)], [(shared, 0.9), (second_only, 0.8)]],
    )

    assert [chunk.id for chunk, _ in results] == [1, 2, 3]
    assert [score for _, score in results] == pytest.approx(
        [1 / 62 + 1 / 61, 1 / 61, 1 / 62]
    )


def test_includes_chunk_found_in_only_one_ranking():
    chunk = make_chunk(1)

    results = reciprocal_rank_fusion([[(chunk, 0.9)]], rank_constant=0)

    assert results == [(chunk, pytest.approx(1.0))]


def test_returns_empty_list_for_empty_ranking():
    assert reciprocal_rank_fusion([[]]) == []


def test_orders_results_by_descending_fused_score():
    first = make_chunk(1)
    second = make_chunk(2)
    third = make_chunk(3)

    results = reciprocal_rank_fusion(
        [[(first, 0.9), (second, 0.8)], [(second, 0.7), (third, 0.6)]],
        rank_constant=0,
    )

    assert [chunk.id for chunk, _ in results] == [2, 1, 3]
    assert [score for _, score in results] == pytest.approx([1.5, 1.0, 0.5])


def test_limits_results_to_top_k():
    chunks = [make_chunk(chunk_id) for chunk_id in range(4)]
    ranking = [(chunk, 0.9 - index / 10) for index, chunk in enumerate(chunks)]

    results = reciprocal_rank_fusion([ranking], rank_constant=0, top_k=2)

    assert [chunk.id for chunk, _ in results] == [0, 1]
