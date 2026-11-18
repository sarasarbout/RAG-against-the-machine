from src.chunking.python_chunker import Python
import re


obj = Python()

def words_in_chunk():
    chunks_tf: dict[int, dict[str, int]] = {}
    words_chunk: list[list[str]] = []
    chunks = obj.main()
    for chunk in chunks:
        source_code = chunk.content
        lines = source_code.splitlines(keepends=True)
        chunk_tokens = []
        for line in lines:
            tokens = re.findall(r"\b\w+\b", line.lower())
            chunk_tokens.extend(tokens)
        words_chunk.append(chunk_tokens)
    for id, elements in enumerate(words_chunk):
        chunk_tokens = {}
        for word in elements:
            if word in chunk_tokens:
                chunk_tokens[word] += 1
            else:
                chunk_tokens[word] = 1
        chunks_tf[id] = chunk_tokens
    print(chunks_tf)


words_in_chunk()