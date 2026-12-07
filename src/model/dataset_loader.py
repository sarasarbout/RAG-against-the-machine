import json
from src.model.models import AnsweredQuestion, RagDataset, UnansweredQuestion


def load_dataset(
    file_path: str,
) -> list[AnsweredQuestion | UnansweredQuestion]:
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    datasets = RagDataset.model_validate(data)

    questions = []

    for question in datasets.rag_questions:
        questions.append(question)

    return questions
