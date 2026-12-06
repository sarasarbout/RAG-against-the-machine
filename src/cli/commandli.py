
import fire
import sys
from src.indexing.index import index, index_semantic, top_k
from src.pipeline.rag_pipeline import answer_dataset, answer
from src.model.search_dataset import search_dataset
from src.evaluation.evaluator import recall


def main():
    try:
        fire.Fire({
            "index": index,
            "index_hybrid": index_semantic,
            "search_dataset": search_dataset,
            "answer_dataset": answer_dataset,
            "answer": answer,
            "search": top_k,
            "evaluate": recall
        })
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
