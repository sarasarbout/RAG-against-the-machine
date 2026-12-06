
from src.indexing.index import Search
from src.chunking.chunk import Chunk
from src.embeddings.semantic_search import SemanticSearch
from src.embeddings.rrf import reciprocal_rank_fusion
from src.utils.util import check_query


class HybridSearch:
    """Combine BM25 and Semantic Search using RRF."""

    def __init__(self, rrf_constant: int = 60):
        if rrf_constant < 0:
            raise ValueError("rrf_constant must be non-negative.")

        self.bm25_search = Search()
        self.semantic_search = SemanticSearch()
        self.rrf_constant = rrf_constant

    def top_k(
        self,
        query: str,
        k: int = 5,
        candidate_k: int = 10,
    ) -> list[Chunk]:

        check_query(query)

        if k <= 0:
            raise ValueError("k must be greater than zero.")

        if candidate_k <= 0:
            raise ValueError("candidate_k must be greater than zero.")

        # Retrieve at least k candidates from each search engine.
        candidate_count = max(k, candidate_k)

        bm25_results = self.bm25_search.top_k(
            query,
            candidate_count,
        )

        semantic_results = self.semantic_search.top_k(
            query,
            candidate_count,
        )

        return reciprocal_rank_fusion(
            bm25_results=bm25_results,
            semantic_results=semantic_results,
            rrf_constant=self.rrf_constant,
            k=k,
        )


# if __name__ == "__main__":
#     hybrid = HybridSearch()

#     query = "What is CUDA?"
#     results = hybrid.top_k(query, k=5, candidate_k=10)

#     for rank, chunk in enumerate(results, start=1):
#         print(f"\nRank: {rank}")
#         print(f"File: {chunk.file_path}")
#         print(f"Content: {chunk.content}")
