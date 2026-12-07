
from src.model.models import StudentSearchResults, RagDataset
import json
from tqdm import tqdm
import sys


def load_both(
    results_path: str,
    datasets_path: str,
) -> tuple[RagDataset, StudentSearchResults]:
    try:
        with open(results_path, "r", encoding="utf-8") as file:
            output = json.load(file)

        with open(datasets_path, "r", encoding="utf-8") as file:
            datasets = json.load(file)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)

    original_dataset = RagDataset.model_validate(datasets)
    retrieved_dataset = StudentSearchResults.model_validate(output)

    return original_dataset, retrieved_dataset


def compare_sources(
    original_dataset: RagDataset,
    retrieved_dataset: StudentSearchResults,
) -> float:
    successful_questions = 0
    qts_len = len(original_dataset.rag_questions)

    for question in tqdm(
        original_dataset.rag_questions,
        desc="evaluating with recall",
        unit="evaluate",
    ):
        found_match = False

        for result in tqdm(
            retrieved_dataset.search_results,
            desc="evaluating with recall",
            unit="recall",
        ):
            if question.question_id == result.question_id:

                expected_sources = question.sources
                retrieved_sources = result.retrieved_sources

                for expected in expected_sources:
                    for retrieved in retrieved_sources:

                        if expected.file_path == retrieved.file_path:
                            if (
                                retrieved.first_character_index
                                <= expected.last_character_index
                                and retrieved.last_character_index
                                >= expected.first_character_index
                            ):
                                found_match = True
                                break

                    if found_match:
                        break

                break

        if found_match:
            successful_questions += 1

    if qts_len == 0:
        return 0.0

    recall_score = (successful_questions / qts_len) * 100

    return recall_score


if __name__ == "__main__":
    original, retrieved = load_both(
        "data/processed/search_results_docs.json",
        "data/datasets/AnsweredQuestions/dataset_docs_public.json"
    )

    recall_score = compare_sources(original, retrieved)

    print(f"Recall@5: {recall_score:.2f}%")


def recall(student_search_results: str, dataset_path: str) -> float:
    original, retrieved = load_both(
        student_search_results,
        dataset_path
    )
    return compare_sources(original, retrieved)
