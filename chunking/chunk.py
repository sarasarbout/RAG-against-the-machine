from pydantic import BaseModel
from ingestion.file_loader import Data
from pathlib import Path


class Chunk(BaseModel):
    chunk_id: int | str
    content: str
    file_path: Path
    start_char: int
    end_char: int
    chunk_type: str

