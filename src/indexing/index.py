from src.chunking.python_chunker import Python
import re
import math


obj = Python()

class Indexing:
    def calculate_tf(self):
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
        return chunks_tf, chunks

    def calculate_df(self):
        index_obj = Indexing()
        chunks_tf, chunks = index_obj.calculate_tf()
        chunks_df: dict[str: int] = {}
        for chunk_id, words in chunks_tf.items():
            for word, frequency in words.items():
                if word in chunks_df:
                    chunks_df[word] += 1
                else:
                    chunks_df[word] = 1
        return chunks_df, chunks

    def calculate_idf(self):
        index_obj = Indexing()
        chunks_df, chunks = index_obj.calculate_df()
        chunks_idf: dict[str: int] = {}
        all_words = []
        N = len(chunks)
        for word, df in chunks_df.items():
            idf = math.log(1 + ((N - df + 0.5)/(df + 0.5)))
            chunks_idf[word] = idf
        return chunks_idf

    def calculate_bm25_score()

def main():
    index_obj = Indexing()
    print(index_obj.calculate_idf())

if __name__ == "__main__":
    main()