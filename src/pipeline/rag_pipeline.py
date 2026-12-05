import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.indexing.index import Search
import json
from pathlib import Path
from src.model.models import (
    MinimalAnswer,
    MinimalSource,
    StudentSearchResultsAndAnswer,
)
from src.utils.util import check_query
from tqdm import tqdm


class RagPipeline:
    def __init__(self):
        self.search_obj = Search()
        self.model_name = "Qwen/Qwen3-0.6B"

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            dtype=torch.float32
        )

        self.model.eval()

    def retrieve(self, query: str, k: int = 5):
        retrieved_chunks = self.search_obj.top_k(query, k)
        return retrieved_chunks

    def build_context(self, retrieved_chunks) -> str:
        context = "\n\n".join(
            chunk.content for chunk in retrieved_chunks
        )
        return context

    def generate_answer(self, query: str, context: str) -> str:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a vLLM codebase assistant. "
                    "Use only the provided context to answer. "
                    "Be accurate and concise. Never guess. "
                    "If evidence is insufficient, say so. "
                    "Return only the final answer."
                )
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{query}"
            }
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt"
        )

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=300,
                do_sample=False
            )

        answer = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )

        return answer.strip()

    def answer_question(self, query: str, k: int = 5) -> str:
        retrieved_chunks = self.retrieve(query, k)
        context = self.build_context(retrieved_chunks)
        answer = self.generate_answer(query, context)
        return answer

    def answer_dataset(
        self,
        dataset_paths: list[str],
        save_directory: str,
        k: int = 5
    ):
        output_directory = Path(save_directory)
        output_directory.mkdir(parents=True, exist_ok=True)

        for dataset_path in tqdm(
            dataset_paths,
            desc="Answer the unanswered questions",
            unit="Dataset",
        ):

            with open(dataset_path, "r", encoding="utf-8") as file:
                data = json.load(file)

            questions = data["rag_questions"]

            answered_questions = []

            for question in questions:

                question_id = question["question_id"]
                query = question["question"]

                retrieved_chunks = self.retrieve(query, k)

                context = self.build_context(retrieved_chunks)

                answer = self.generate_answer(query, context)

                retrieved_sources = []

                for chunk in retrieved_chunks:
                    source = MinimalSource(
                        file_path=str(
                            Path(chunk.file_path).resolve().relative_to(
                                Path.cwd().resolve()
                            )
                        ),
                        first_character_index=chunk.start_char,
                        last_character_index=chunk.end_char,
                    )

                    retrieved_sources.append(source)

                answered_question = MinimalAnswer(
                    question_id=question_id,
                    question=query,
                    retrieved_sources=retrieved_sources,
                    answer=answer,
                )

                answered_questions.append(answered_question)

            final_results = StudentSearchResultsAndAnswer(
                search_results=answered_questions,
                k=k,
            )

            filename = Path(dataset_path).name

            output_file = output_directory / filename

            with output_file.open("w", encoding="utf-8") as file:
                json.dump(
                    final_results.model_dump(),
                    file,
                    indent=4,
                    ensure_ascii=False,
                )

            print(f"Answers saved to {output_file}")


def answer_dataset(
    dataset_paths: list[str],
    save_directory: str,
    k: int = 5
):
    rag = RagPipeline()

    return rag.answer_dataset(
        dataset_paths=dataset_paths,
        save_directory=save_directory,
        k=k
    )


def answer(query, k: int):
    check_query(query)
    # validate_k(k)
    rag = RagPipeline()
    answer = rag.answer_question(query, k)
    return answer
