from oepnv_knowledge_assistant.ingestion import Chunk


def reciprocal_rank_fusion(
    rankings: list[list[tuple[Chunk, float]]],
    rank_constant: int = 60,
    top_k: int = 10,
) -> list[tuple[Chunk, float]]:
    """Precondition: Each individual ranked list must contain unique chunk IDs."""
    accumulator = {}
    lookup_map = {}

    def calculate_rrf(rank):
        return 1 / (rank_constant + rank)

    for inner_list in rankings:
        for index, (chunk, _) in enumerate(inner_list, start=1):
            lookup_map[chunk.id] = chunk
            accumulator[chunk.id] = accumulator.get(chunk.id, 0.0) + calculate_rrf(
                index
            )
    # sorted list of (chunk.ids, RRF_scores)
    sorted_list = sorted(accumulator.items(), key=lambda item: item[1], reverse=True)
    return [(lookup_map[chunk_id], score) for chunk_id, score in sorted_list[:top_k]]
