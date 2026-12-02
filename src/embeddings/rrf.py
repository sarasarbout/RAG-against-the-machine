
from collections import defaultdict
from src.indexing.index import Indexing, top_k
from src.chunking.chunk import Chunk
from src.embeddings.embedder import Embedder
from src.embeddings.semantic_search import SemanticSearch
from pathlib import Path


def reciprocal_rank_fusion(
    bm25_results: list[Chunk],
    semantic_results: list[Chunk],
    rrf_constant: int = 60,
    k: int = 5,
) -> list[Chunk]:
    """Combine BM25 and Semantic Search rankings using RRF.

    Returns unique chunks ranked by their combined RRF scores.
    """

    if rrf_constant < 0:
        raise ValueError("rrf_constant must be non-negative.")

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    scores = defaultdict(float)
    chunks_by_key = {}

    def chunk_key(chunk: Chunk) -> tuple[str, int, int]:
        return (
            str(chunk.file_path),
            chunk.start_char,
            chunk.end_char,
        )

    for results in (bm25_results, semantic_results):

        for rank, chunk in enumerate(results, start=1):

            key = chunk_key(chunk)

            scores[key] += 1 / (rrf_constant + rank)

            chunks_by_key[key] = chunk

    ranked_keys = sorted(
        scores,
        key=lambda key: scores[key],
        reverse=True,
    )

    return [
        chunks_by_key[key]
        for key in ranked_keys[:k]
    ]


if __name__ == "__main__":
    query = "What is vLLM?"
    semanticer = SemanticSearch()
    bm25_results = top_k(query, k=5)
    semantic_results = semanticer.top_k(query, k=5)
    results = reciprocal_rank_fusion(
        bm25_results,
        semantic_results,
        k=3,
    )

    for rank, chunk in enumerate(results, start=1):
        print(rank, chunk.content)