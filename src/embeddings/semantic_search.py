import numpy as np
from pathlib import Path
from functools import cached_property

from src.chunking.chunk import Chunk
from src.embeddings.embedder import Embedder
from src.indexing.index import IndexerSaver
from src.utils.util import validate_k, check_query
import sys


class SemanticSearch:
    def __init__(self, processed_dir: Path = Path("data/processed")) -> None:
        self.processed_dir = processed_dir
        self.embedder = Embedder()
        self.saver = IndexerSaver()

    @cached_property
    def _search_data(self) -> tuple[list[Chunk], np.ndarray]:
        chunks, *_ = self.saver.load_index()
        try:
            embeddings = self.saver.load_embeddings(self.processed_dir)
        except FileNotFoundError as e:
            print(f"Error: {e}")
            sys.exit(1)

        if len(chunks) != len(embeddings):
            raise ValueError("Chunk and embeddings are not aligned.")
        return chunks, embeddings

    def top_k(self, query: str, k: int = 5) -> list[Chunk]:
        check_query(query)
        chunks, embeddings = self._search_data
        validate_k(k, len(chunks))
        query_embedding = self.embedder.embed_query(query)

        """calculate the cosine similarity between the query and the chunks"""
        scores = embeddings @ query_embedding
        """argsort returns the index of each score in ascending order, [::-1] descending order"""
        top_indices = np.argsort(scores)[::-1][:k]
        return [chunks[int(i)] for i in top_indices]
