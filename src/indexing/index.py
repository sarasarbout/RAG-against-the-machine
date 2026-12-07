from functools import cached_property
from src.chunking.python_chunker import Python
import re
import math
from src.chunking.chunk import Chunk
import json
from pathlib import Path
import sys
from src.utils.util import validate_k, validate_chunk_size, check_query
from tqdm import tqdm
import numpy as np
from typing import cast


class Indexing:

    def tokenize(self, text: str) -> list[str]:
        """this function tokenize and handles the camelCase, and PascalCase"""
        text = text.replace("_", " ")
        text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
        text = re.sub(r"([A-Z])([A-Z][a-z])", r"\1 \2", text)
        return re.findall(r"\b\w+\b", text.lower())

    def calculate_tf(
        self,
        max_chunk_size: int = 4444,
    ) -> tuple[dict[int, dict[str, int]], list[Chunk]]:
        validate_chunk_size(max_chunk_size)
        chunks_tf: dict[int, dict[str, int]] = {}
        obj = Python()
        chunks = obj.main(max_chunk_size=max_chunk_size)

        for chunk in tqdm(chunks, desc="calculating tf", unit="tf"):
            path_tokens = self.tokenize(str(chunk.file_path))
            content_tokens = self.tokenize(chunk.content)
            tokens = path_tokens + content_tokens

            term_frequencies: dict[str, int] = {}

            for word in tokens:
                if word in term_frequencies:
                    term_frequencies[word] += 1
                else:
                    term_frequencies[word] = 1

            chunks_tf[chunk.chunk_id] = term_frequencies

        return chunks_tf, chunks

    def calculate_df(
        self,
        chunks_tf: dict[int, dict[str, int]],
    ) -> dict[str, int]:
        chunks_df: dict[str, int] = {}

        for words in tqdm(chunks_tf.values(), desc="calculate df", unit="df"):
            for word in words:
                if word in chunks_df:
                    chunks_df[word] += 1
                else:
                    chunks_df[word] = 1

        return chunks_df

    def calculate_idf(
        self,
        chunks_df: dict[str, int],
        N: int,
    ) -> dict[str, float]:
        chunks_idf: dict[str, float] = {}
        for word, df in tqdm(
            chunks_df.items(), desc="calculate idf", unit="idf"
        ):
            idf = math.log(1 + ((N - df + 0.5)/(df + 0.5)))
            chunks_idf[word] = idf
        return chunks_idf

    def prepare_statistics(
        self,
        max_chunk_size: int = 2000,
    ) -> tuple[
        list[Chunk],
        dict[int, dict[str, int]],
        dict[str, int],
        dict[str, float],
        float,
        dict[int, int],
    ]:
        validate_chunk_size(max_chunk_size)
        try:
            chunks_tf, chunks = self.calculate_tf(max_chunk_size)
        except ValueError as e:
            print(f"Error: {e}")
            sys.exit(1)
        chunks_df = self.calculate_df(chunks_tf)

        N = len(chunks)

        chunks_idf = self.calculate_idf(chunks_df, N)

        chunks_len: dict[int, int] = {}
        total_len = 0

        for chunk in tqdm(
            chunks, desc="tokenize the chunks", unit="statistics"
        ):
            content_tokens = self.tokenize(chunk.content)
            path_tokens = self.tokenize(str(chunk.file_path))
            tokens = content_tokens + path_tokens
            chunk_length = len(tokens)

            chunks_len[chunk.chunk_id] = chunk_length
            total_len += chunk_length

        avg_len = total_len / N if N else 0

        return chunks, chunks_tf, chunks_df, chunks_idf, avg_len, chunks_len

    def calculate_bm25_score(
        self,
        chunks: list[Chunk],
        user_query: str,
        chunks_tf: dict[int, dict[str, int]],
        chunks_idf: dict[str, float],
        avg_len: float,
        chunks_len: dict[int, int]
    ) -> dict[int, float]:
        """This function calculate the bm25 score for each chunk,
        and it returns a dict with chunk_id and bm25 score"""

        check_query(user_query)

        STOP_WORDS = {
            "what", "are", "the", "is", "a", "an",
            "for", "in", "on", "of", "and", "or",
            "to", "does", "do", "how", "which",
            "this", "that", "with", "from", " "
        }
        tokens = [
            token
            for token in self.tokenize(user_query)
            if token not in STOP_WORDS
        ]
        bm25_scores: dict[int, float] = {}
        if avg_len == 0:
            return {}
        for chunk in tqdm(chunks, desc="Calculate BM25", unit="BM25"):
            score = 0.0
            for token in tokens:
                """We handle if a word doesn't appear in the chunks,
                returns 0 in both TF and IDF"""
                tf = chunks_tf[chunk.chunk_id].get(token, 0)
                idf = chunks_idf.get(token, 0)
                chunk_length = chunks_len[chunk.chunk_id]
                """k: controls how much BM25 cares about the repetition"""
                """b: adjusts the score based on the chunk length."""
                k1 = 0.6
                b = 0.6

                numerator = tf * (k1 + 1)
                denominator = tf + k1 * (
                    1 - b + b * (chunk_length / avg_len)
                )
                score += idf * (numerator / denominator)
            bm25_scores[chunk.chunk_id] = score
        return bm25_scores

    """Return the top-k chunks relevant to the user's query."""
    def select_topk(
        self,
        bm25_scores: dict[int, float],
        k: int,
        chunks: list[Chunk]
    ) -> list[Chunk]:

        sorted_scores = sorted(
            bm25_scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        top_k = sorted_scores[:k]

        chunks_by_id = {
            chunk.chunk_id: chunk
            for chunk in chunks
        }

        top_chunks = [
            chunks_by_id[chunk_id]
            for chunk_id, score in top_k
            if chunk_id in chunks_by_id
        ]

        return top_chunks


"""This function saves the chunks and the statistics"""


class IndexerSaver:
    def save_index(
        self,
        chunks: list[Chunk],
        chunks_tf: dict[int, dict[str, int]],
        chunks_df: dict[str, int],
        chunks_idf: dict[str, float],
        avg_len: float,
        chunks_len: dict[int, int],
        processed_dir: Path = Path("data/processed")
    ) -> None:
        """(parents=True) means before creating target dir
        ,create all the missing parents too"""

        """If the directory exists, continue without raising an error."""
        processed_dir.mkdir(parents=True, exist_ok=True)
        """model_dump() convert python object into normal python dict"""
        chunks_data = [
            chunk.model_dump(mode="json")
            for chunk in chunks
        ]
        chunks_path = processed_dir / "chunks.json"
        """ensure_ascii=False preserves special
        characters in their original form."""
        with chunks_path.open("w", encoding="utf-8") as file:
            json.dump(
                chunks_data,
                file,
                indent=2,
                ensure_ascii=False
            )
        statistics = {
            "chunks_tf": chunks_tf,
            "chunks_df": chunks_df,
            "chunks_idf": chunks_idf,
            "avg_len": avg_len,
            "chunks_len": chunks_len
        }
        statistics_path = processed_dir / "statistics.json"
        with statistics_path.open("w", encoding="utf-8") as file:
            json.dump(
                statistics,
                file,
                indent=2,
                ensure_ascii=False
            )
        (processed_dir / "embeddings.npy").unlink(missing_ok=True)
        print("Ingestion complete! Indices saved under data/processed")

    def load_index(
        self,
    ) -> tuple[
        list[Chunk],
        dict[int, dict[str, int]],
        dict[str, int],
        dict[str, float],
        float,
        dict[int, int],
    ]:
        chunks_path = Path("data/processed/chunks.json")
        statistics_path = Path("data/processed/statistics.json")

        try:
            with chunks_path.open("r", encoding="utf-8") as file:
                chunks_data = json.load(file)

            with statistics_path.open("r", encoding="utf-8") as file:
                statistics = json.load(file)
        except FileNotFoundError as e:
            print(f"Error: {e} ,you must run 'make index'")
            sys.exit(1)

        chunks = [
            Chunk(**chunk_data)
            for chunk_data in chunks_data
        ]

        chunks_tf = {
            int(chunk_id): words
            for chunk_id, words in statistics["chunks_tf"].items()
        }

        chunks_df: dict[str, int] = statistics["chunks_df"]
        chunks_idf: dict[str, float] = statistics["chunks_idf"]
        avg_len: float = statistics["avg_len"]

        chunks_len = {
            int(chunk_id): length
            for chunk_id, length in statistics["chunks_len"].items()
        }

        return chunks, chunks_tf, chunks_df, chunks_idf, avg_len, chunks_len

    def load_embeddings(
        self,
        processed_dir: Path = Path("data/processed")
    ) -> np.ndarray:

        embeddings_path = processed_dir / "embeddings.npy"

        if not embeddings_path.exists():
            raise FileNotFoundError(
                f"Embeddings file not found: {embeddings_path}"
            )

        embeddings = np.load(embeddings_path)

        return cast(
            np.ndarray,
            np.asarray(embeddings, dtype=np.float32),
        )

    def save_embeddings(
        self,
        embeddings: np.ndarray,
        chunks: list[Chunk],
        processed_dir: Path = Path("data/processed")
    ) -> None:
        if len(embeddings) != len(chunks):
            raise ValueError(
                "The number of embeddings doesn't match the number of chunks!"
            )
        np.save(processed_dir / "embeddings.npy", embeddings)


class Search:
    """cached property: Load once, reuse many times(uses cached value)"""
    @cached_property
    def _index_data(
        self,
    ) -> tuple[
        list[Chunk],
        dict[int, dict[str, int]],
        dict[str, int],
        dict[str, float],
        float,
        dict[int, int],
    ]:
        return IndexerSaver().load_index()

    def top_k(self, user_query: str, k: int) -> list[Chunk]:
        check_query(user_query)
        (
            chunks,
            chunks_tf,
            _,
            chunks_idf,
            avg_len,
            chunks_len
        ) = self._index_data
        validate_k(k, len(chunks))

        index = Indexing()
        try:
            scores = index.calculate_bm25_score(
                chunks,
                user_query,
                chunks_tf,
                chunks_idf,
                avg_len,
                chunks_len
            )
        except ValueError as e:
            print(f"Error: {e}")
            sys.exit(1)
        bm25_scores = {}
        for chunk_id, score in tqdm(
            scores.items(),
            desc="calculating the top k chunks",
            unit="top chunks",
        ):
            if score > 0:
                bm25_scores[chunk_id] = score

        top_chunks = index.select_topk(
            bm25_scores,
            k,
            chunks
        )
        return top_chunks


def index(max_chunk_size: int = 2000, k: int = 5) -> None:
    """Build and save the lexical index under data/processed."""
    validate_chunk_size(max_chunk_size)
    index_obj = Indexing()
    saver = IndexerSaver()
    try:
        (
            chunks,
            chunks_tf,
            chunks_df,
            chunks_idf,
            avg_len,
            chunks_len
        ) = index_obj.prepare_statistics(max_chunk_size)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    validate_k(k, len(chunks))

    saver.save_index(
        chunks,
        chunks_tf,
        chunks_df,
        chunks_idf,
        avg_len,
        chunks_len
    )


def index_semantic() -> None:
    """Build semantic embeddings for the existing lexical index."""
    processed_dir = Path("data/processed")
    if (
        not (processed_dir / "chunks.json").is_file()
        or not (processed_dir / "statistics.json").is_file()
    ):
        raise ValueError(
            "The lexical index is missing. Run `make index` first."
        )

    from src.embeddings.embedder import Embedder

    saver = IndexerSaver()
    chunks, *_ = saver.load_index()
    embeddings = Embedder().embed_chunks(chunks)
    saver.save_embeddings(embeddings, chunks)
    print("Semantic embeddings saved under data/processed")


"""this function is for the CLI it returns the top k chunks for a query"""


def top_k(query: str, k: int = 5) -> list[Chunk]:
    searcher = Search()
    check_query(query)
    try:
        top_chunks = searcher.top_k(query, k)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    return top_chunks
