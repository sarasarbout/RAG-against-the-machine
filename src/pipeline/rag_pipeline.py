from src.indexing.index import Search
import requests


class RagPipeline:
    def __init__(self):
        self.search_obj = Search()

    def retrieve(self, query: str, k: int = 5):
        retrieved_chunks = self.search_obj.top_k(query, k)
        return retrieved_chunks

    def build_context(self, retreived_chunks):
        context = "\n\n".join(
            chunk.content for chunk in retreived_chunks
        )
        return context

    def generate_answer(self, query: str, context: str):
        prompt = f"""
        You are an assistant specialized in the vLLm codebase.
        Answer the question using only the provided context.
        If the answer cannot be found in the context ,
        state: "The answer is not available in the provided context.
        Do not use outise knowledge.
        
        Context:
        {context}
        Question:
        {query}
        """
        response = requests.post(
            "http://127.0.0.1:8080/v1/chat/completions",
        json={
            "model": "Qwen3-0.6B",
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "max_tokens": 300,
            "temperature": 0.2,
            "stream": False
        },
        timeout=120
        )
        response.raise_for_status()
        result = response.json()
        answer = result["choices"][0]["message"]["content"]
        return answer.strip()

    def answer_question(self, query: str, k: int = 5):
        retrieved_chunks = self.retrieve(query, k)
        context = self.build_context(retrieved_chunks)
        answer = self.generate_answer(query, context)
        return answer

    def answer_dataset(self, dataset_path: str, save_directoy: str):
        pass


def pipeline():
    obj = RagPipeline()

    query = "What is PagedAttention?"

    retrieved_chunks = obj.retrieve(query, k=5)

    print("\n========== RETRIEVED CHUNKS ==========\n")

    for chunk in retrieved_chunks:
        print(f"File: {chunk.file_path}")
        print(f"Content:\n{chunk.content}")
        print("\n--------------------------------------\n")

    context = obj.build_context(retrieved_chunks)
    answer = obj.generate_answer(query, context)

    print("\n========== GENERATED ANSWER ==========\n")
    print(answer)