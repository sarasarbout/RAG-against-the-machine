
from collections.abc import Callable
from src.model.dataset_loader import load_dataset
from src.indexing.index import Search
from src.chunking.chunk import Chunk
from src.model.models import (
    MinimalSource,
    MinimalSearchResults,
    StudentSearchResults,
)
from pathlib import Path
import json
from tqdm import tqdm
import sys


def search_dataset(
    dataset_path: str,
    k: int = 5,
    save_directory: str = "data/processed",
    filename: str | None = None,
    hybrid: bool = False,
    semantic: bool = False
) -> StudentSearchResults:

    if hybrid and semantic:
        raise ValueError("Choose either semantic or hybrid search, not both.")

    if hybrid:
        search_mode = "hybrid"
    elif semantic:
        search_mode = "semantic"
    else:
        search_mode = "lexical"

    search_query: Callable[[str], list[Chunk]]
    if hybrid:
        from src.embeddings.hybrid_search import HybridSearch

        hybrid_searcher = HybridSearch()

        def search_hybrid_query(query: str) -> list[Chunk]:
            return hybrid_searcher.top_k(
                query, k=k, candidate_k=max(10, k)
            )

        search_query = search_hybrid_query
    elif semantic:
        from src.embeddings.semantic_search import SemanticSearch

        semantic_searcher = SemanticSearch()

        def search_semantic_query(query: str) -> list[Chunk]:
            return semantic_searcher.top_k(query, k=k)

        search_query = search_semantic_query
    else:
        lexical_searcher = Search()

        def search_lexical_query(query: str) -> list[Chunk]:
            return lexical_searcher.top_k(query, k=k)

        search_query = search_lexical_query
    questions = load_dataset(dataset_path)
    all_results = []

    for question in tqdm(
        questions, desc="Process answered results", unit="question"
    ):
        results = search_query(question.question)
        retrieved_sources = []

        for result in results:
            source = MinimalSource(
                file_path=str(
                    Path(result.file_path).resolve().relative_to(
                        Path.cwd().resolve()
                    )
                ),
                first_character_index=result.start_char,
                last_character_index=result.end_char,
            )
            retrieved_sources.append(source)

        search_results = MinimalSearchResults(
            question_id=question.question_id,
            question=question.question,
            retrieved_sources=retrieved_sources,
        )
        all_results.append(search_results)

    student_results = StudentSearchResults(
        search_results=all_results,
        k=k,
    )

    output_directory = Path(save_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    if filename is None:
        filename = (
            f"{Path(dataset_path).stem}_{search_mode}_search_results.json"
        )
    output_file = output_directory / filename

    try:
        with output_file.open("w", encoding="utf-8") as file:
            json.dump(
                student_results.model_dump(),
                file,
                indent=4,
                ensure_ascii=False,
            )
    except FileNotFoundError as e:
        print(f"Error {e}")
        sys.exit(1)

    # print(f"{search_mode.title()} search results saved to {output_file}")
    return student_results
