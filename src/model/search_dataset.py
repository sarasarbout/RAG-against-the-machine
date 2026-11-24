from src.model.dataset_loader import load_dataset
from src.pipeline.rag_pipeline import Search
from src.model.models import (
    MinimalSource,
    MinimalSearchResults,
    StudentSearchResults,
)
from pathlib import Path
import json


def search_dataset(file_path: str, k: int = 5):
    searcher = Search()
    questions = load_dataset(file_path)
    all_results = []

    for question in questions:
        results = searcher.top_k(question.question, k=5)
        retrieved_sources = []

        for result in results:
            source = MinimalSource(
                file_path=str(
                    Path(result.file_path).resolve().relative_to(Path.cwd().resolve())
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
    return StudentSearchResults(
        search_results=all_results,
        k=k
    )


if __name__ == "__main__":
    results = search_dataset(
        "data/datasets/AnsweredQuestions/dataset_docs_public.json"
    )
    with open("data/processed/search_results_docs.json", "w", encoding="utf-8") as file:
        json.dump(results.model_dump(), file, indent=4,ensure_ascii=False)