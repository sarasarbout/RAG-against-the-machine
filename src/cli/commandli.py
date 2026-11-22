
import fire

from src.indexing.index import index, search
from src.pipeline.rag_pipeline import pipeline


def main():
    fire.Fire({
        "index": index,
        "search": search,
        "pipeline": pipeline
    })


if __name__ == "__main__":
    main()
