
import fire

from src.indexing.index import index, search


def main():
    fire.Fire({
        "index": index,
        "search": search
    })


if __name__ == "__main__":
    main()
