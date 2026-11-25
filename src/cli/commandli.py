
import fire

from src.indexing.index import index, search
# from src.pipeline.rag_pipeline import pipeline
from src.model.search_dataset import search_dataset



def main():
    fire.Fire({
        "index": index,
        "search": search,
        # "pipeline": pipeline,
        "search_dataset": search_dataset
    })


if __name__ == "__main__":
    main()
