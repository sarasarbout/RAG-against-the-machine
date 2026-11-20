from src.chunking.python_chunker import Python
import re
import math
from src.chunking.chunk import Chunk


obj = Python()

class Indexing:
    def calculate_tf(self):
        chunks_tf: dict[int, dict[str, int]] = {}
        chunks = obj.main()

        for chunk in chunks:
            tokens = re.findall(r"\b\w+\b", chunk.content.lower())

            term_frequencies: dict[str, int] = {}

            for word in tokens:
                if word in term_frequencies:
                    term_frequencies[word] += 1
                else:
                    term_frequencies[word] = 1

            chunks_tf[chunk.chunk_id] = term_frequencies

        return chunks_tf, chunks

    def calculate_df(self, chunks_tf):
        chunks_df: dict[str, int] = {}

        for words in chunks_tf.values():
            for word in words:
                if word in chunks_df:
                    chunks_df[word] += 1
                else:
                    chunks_df[word] = 1

        return chunks_df

    def calculate_idf(self, chunks_df, N):
        index_obj = Indexing()
        chunks_idf: dict[str: int] = {}
        _, chunks = index_obj.calculate_tf()
        for word, df in chunks_df.items():
            idf = math.log(1 + ((N - df + 0.5)/(df + 0.5)))
            chunks_idf[word] = idf
        return chunks_idf
    
    
    def prepare_statistics(self):
        chunks_tf, chunks = self.calculate_tf()

        chunks_df = self.calculate_df(chunks_tf)

        N = len(chunks)

        chunks_idf = self.calculate_idf(chunks_df, N)

        chunks_len: dict[int, int] = {}
        total_len = 0

        for chunk in chunks:
            tokens = re.findall(r"\b\w+\b", chunk.content.lower())
            chunk_length = len(tokens)

            chunks_len[chunk.chunk_id] = chunk_length
            total_len += chunk_length

        avg_len = total_len / N if N else 0

        return chunks_tf, chunks_df, chunks_idf, avg_len, chunks_len


    def calculate_bm25_score(self, chunks: list[Chunk]):
        obj = Indexing()
        chunks_tf, chunks_df, chunks_idf, avg_len, chunks_len = obj.prepare_statistics()
        query = "I wanna talk about food"
        tokens = re.findall(r"\b\w+\b", query.lower())
        bm25_scores = []
        for chunk in chunks:
            score = 0.0
            for token in tokens:
                tf = chunks_tf[chunk.chunk_id].get(token, 0)
                idf = chunks_idf.get(token, 0)
                chunk_length = chunks_len[chunk.chunk_id]
                k1 = 1.5
                b = 0.75

                numerator = tf * (k1 + 1)

                denominator = tf + k1 * (
                    1 - b + b * (chunk_length / avg_len)
                )

                score += idf * (numerator / denominator)
            bm25_scores.append(score)
        return bm25_scores



def main():
    index_obj = Indexing()
    _, chunks = (index_obj.calculate_tf())
    # chunks_tf, chunks_df, chunks_idf, avg_len, chunks_len = index_obj.prepare_statistics()
    # print(f"TF of each word in the chunk: {chunks_tf}\n")
    # print(f"df of each token in the chunks: {chunks_df}\n")
    # print(f"rarity of each word over the chunks {chunks_idf}\n")
    # print(f"Average length of the chunks {avg_len}\n")
    # print(f"the length of each chunk {chunks_len}\n")
    print(index_obj.calculate_bm25_score(chunks))


if __name__ == "__main__":
    main()