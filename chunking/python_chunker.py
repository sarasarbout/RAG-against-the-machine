from ingestion.file_loader import read_file, Data
from chunking.chunk import Chunk
import ast

def chunk_python(document: Data) -> list[Chunk]:
    