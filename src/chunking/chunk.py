from pydantic import BaseModel
from pathlib import Path


class Chunk(BaseModel):
    chunk_id: int
    content: str
    file_path: Path
    start_char: int
    end_char: int
    chunk_type: str
