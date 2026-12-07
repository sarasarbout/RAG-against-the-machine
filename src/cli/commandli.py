
import fire
import sys
from src.indexing.index import index, index_semantic, top_k
from src.pipeline.rag_pipeline import answer_dataset, answer
from src.model.search_dataset import search_dataset
from src.evaluation.evaluator import recall


def search_dataset_cli(
    dataset_path: str,
    k: int = 5,
    save_directory: str = "data/processed",
    filename: str | None = None,
    hybrid: bool = False,
    semantic: bool = False,
) -> None:
    search_dataset(
        dataset_path=dataset_path,
        k=k,
        save_directory=save_directory,
        filename=filename,
        hybrid=hybrid,
        semantic=semantic,
    )


def answer_dataset_cli(
    student_search_results_path: str,
    save_directory: str,
) -> None:
    answer_dataset(
        student_search_results_path=student_search_results_path,
        save_directory=save_directory,
    )


def main() -> None:
    try:
        fire.Fire({
            "index": index,
            "index_hybrid": index_semantic,
            "search_dataset": search_dataset_cli,
            "answer_dataset": answer_dataset_cli,
            "answer": answer,
            "search": top_k,
            "evaluate": recall
        })
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
