
from src.model.dataset_loader import load_dataset
from src.indexing.index import Search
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
    hybrid: bool = False
) -> StudentSearchResults:

    if hybrid:
        from src.embeddings.hybrid_search import HybridSearch

        searcher = HybridSearch()
    else:
        searcher = Search()
    questions = load_dataset(dataset_path)
    all_results = []

    for question in tqdm(
        questions, desc="Process answered results", unit="question"
    ):
        if hybrid:
            results = searcher.top_k(
                question.question, k=k, candidate_k=max(10, k)
            )
        else:
            results = searcher.top_k(question.question, k=k)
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
        filename = f"{Path(dataset_path).stem}_search_results.json"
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

    search_type = "Hybrid" if hybrid else "Lexical"
    print(f"{search_type} search results saved to {output_file}")
    return student_results
