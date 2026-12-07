import torch
from typing import cast
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.chunking.chunk import Chunk
from src.indexing.index import IndexerSaver, Search
import json
from pathlib import Path
from src.model.models import (
    MinimalAnswer,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from src.utils.util import check_query
from tqdm import tqdm


class RagPipeline:
    def __init__(self) -> None:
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

    def retrieve(self, query: str, k: int = 5) -> list[Chunk]:
        retrieved_chunks = self.search_obj.top_k(query, k)
        return retrieved_chunks

    def build_context(self, retrieved_chunks: list[Chunk]) -> str:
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

        prompt = cast(
            str,
            self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False
            ),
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

        answer = cast(
            str,
            self.tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True
            ),
        )

        return answer.strip()

    def answer_question(self, query: str, k: int = 5) -> str:
        retrieved_chunks = self.retrieve(query, k)
        context = self.build_context(retrieved_chunks)
        answer = self.generate_answer(query, context)
        return answer

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str,
    ) -> StudentSearchResultsAndAnswer:
        results_path = Path(student_search_results_path)
        if not results_path.is_file():
            raise ValueError(
                f"Student search results file not found: {results_path}"
            )

        with results_path.open("r", encoding="utf-8") as file:
            student_results = StudentSearchResults.model_validate(
                json.load(file)
            )

        chunks, *_ = IndexerSaver().load_index()
        chunks_by_source: dict[tuple[Path, int, int], Chunk] = {
            (
                chunk.file_path.resolve(),
                chunk.start_char,
                chunk.end_char,
            ): chunk
            for chunk in chunks
        }

        output_directory = Path(save_directory)
        output_directory.mkdir(parents=True, exist_ok=True)

        questions = student_results.search_results
        print(f"Loaded {len(questions)} questions")
        answered_questions = []

        for question in tqdm(
            questions,
            desc="Generate answers",
            unit="question",
        ):
            retrieved_chunks = []
            for source in question.retrieved_sources:
                source_key = (
                    Path(source.file_path).resolve(),
                    source.first_character_index,
                    source.last_character_index,
                )
                chunk = chunks_by_source.get(source_key)
                if chunk is None:
                    raise ValueError(
                        "Retrieved source is not present in the current "
                        f"index: {source.file_path} "
                        f"({source.first_character_index}-"
                        f"{source.last_character_index}). Re-run search "
                        "after indexing the corpus."
                    )
                retrieved_chunks.append(chunk)

            context = self.build_context(retrieved_chunks)
            answer = self.generate_answer(question.question, context)
            answered_questions.append(
                MinimalAnswer(
                    question_id=question.question_id,
                    question=question.question,
                    retrieved_sources=question.retrieved_sources,
                    answer=answer,
                )
            )

        print(
            f"Processed {len(answered_questions)} of "
            f"{len(questions)} questions"
        )
        final_results = StudentSearchResultsAndAnswer(
            search_results=answered_questions,
            k=student_results.k,
        )
        output_file = output_directory / results_path.name
        with output_file.open("w", encoding="utf-8") as file:
            json.dump(
                final_results.model_dump(),
                file,
                indent=4,
                ensure_ascii=False,
            )

        print(
            "Saved student_search_results_and_answer to "
            f"{output_file}"
        )
        return final_results


def answer_dataset(
    student_search_results_path: str,
    save_directory: str,
) -> StudentSearchResultsAndAnswer:
    rag = RagPipeline()

    return rag.answer_dataset(
        student_search_results_path=student_search_results_path,
        save_directory=save_directory,
    )


def answer(query: str, k: int) -> str:
    check_query(query)
    # validate_k(k)
    rag = RagPipeline()
    answer = rag.answer_question(query, k)
    return answer
