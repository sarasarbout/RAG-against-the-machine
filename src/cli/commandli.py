
import fire
import sys
from src.indexing.index import index, top_k
from src.pipeline.rag_pipeline import answer_dataset, answer
from src.model.search_dataset import search_dataset



def main():
    try:
        fire.Fire({
            "index": index,
            "search_dataset": search_dataset,
            "answer_dataset": answer_dataset,
            "answer": answer,
            "search": top_k,
        })
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
