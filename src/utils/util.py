def validate_k(k: int, chunks_len: int) -> None:
    if not isinstance(k, int) or isinstance(k, bool):
        raise ValueError("K must be an integer")

    if k <= 0 or k > chunks_len:
        raise ValueError(
            "K must be a positive integer <= chunks_len"
        )


def validate_chunk_size(max_chunks_size: int) -> None:
    if max_chunks_size <= 0 or max_chunks_size > 2000:
        raise ValueError("'max_chunk_size' must be <= 2000 and > 0")


def check_query(query: str) -> None:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")
