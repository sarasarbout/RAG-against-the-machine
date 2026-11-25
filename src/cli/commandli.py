
import fire

from src.indexing.index import index
from src.pipeline.rag_pipeline import answer_dataset, answer
from src.model.search_dataset import search_dataset



def main():
    fire.Fire({
        "index": index,
        "search_dataset": search_dataset,
        "answer_dataset": answer_dataset,
        "answer": answer
    })


if __name__ == "__main__":
    main()
