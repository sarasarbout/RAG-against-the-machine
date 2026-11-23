import json
from src.models import RagDataset

def load_dataset(file_path: str) -> RagDataset:
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    dataset = RagDataset.model_validate(data)
    return dataset