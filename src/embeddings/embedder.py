import numpy as np
from typing import cast
from sentence_transformers import SentenceTransformer
from src.chunking.chunk import Chunk
from pathlib import Path


class Embedder:

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    ) -> None:
        """use CPU in case of no GPU was found"""
        self.model = SentenceTransformer(model_name, device="cpu")

    def embed_documents(
        self,
        texts: list[str],
        batch_size: int = 32
    ) -> np.ndarray:

        if not texts:
            raise ValueError("Cannot embed an empty list of documents.")

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return cast(
            np.ndarray,
            np.asarray(embeddings, dtype=np.float32),
        )

    def embed_query(self, query: str) -> np.ndarray:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        embedding = self.model.encode(
            [query],
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        # float32 uses less memory than float64
        # and is commonly used for machine learning calculations.
        return cast(
            np.ndarray,
            np.asarray(embedding[0], dtype=np.float32),
        )

    def embed_chunks(self, chunks: list[Chunk]) -> np.ndarray:

        if not chunks:
            raise ValueError("Cannot embed an empty list of chunks.")

        texts = [chunk.content for chunk in chunks]

        return self.embed_documents(texts)

    def save_embeddings(
        self, embeddings: np.ndarray, output_directory: Path
    ) -> None:
        python_chunker = PythonChunker()
        all_chunks = python_chunker.main()
        chunks_embeddings = self.embed_chunks(all_chunks)
        np.save(output_directory, chunks_embeddings)


if __name__ == "__main__":

    from src.chunking.python_chunker import PythonChunker

    python_chunker = PythonChunker()
    embedder = Embedder()

    all_chunks = python_chunker.main()

    embeddings = embedder.embed_chunks(all_chunks)

    output_directory = Path("data/processed")
    output_directory = output_directory / "embeddings.npy"
    embedder.save_embeddings(embeddings, output_directory)
