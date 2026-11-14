from ingestion.file_loader import read_file, Data
from ingestion.file_scanner import scan_files
from chunking.chunk import Chunk
import ast
from pathlib import Path
from itertools import count
import math


PROJECT_ROOT = Path(__file__).resolve().parents[1]
path = PROJECT_ROOT / "vllm-0.10.2"
CHUNK_SIZE = 2000


def chunk_python(document: Data) -> list[Chunk]:
    if document.file_type != ".py":
        raise ValueError("Expected a Python document!")

    source_code = document.content
    tree = ast.parse(source_code)
    lines = source_code.splitlines(keepends=True)
    elements = []
    chunks = []

    """Asynchronous (AsyncFunctionDef) handled as well! ,are the function that
    can stops temp waiting for a process to finish until they can run"""
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            element_type = "function"
        elif isinstance(node, (ast.ClassDef)):
            element_type = "class"
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            element_type = "import"
        else:
            element_type = "other"

        start_char = sum(
            len(line) for line in lines[:node.lineno - 1]
        )
        end_char = sum(
            len(line) for line in lines[:node.end_lineno]
        )
        content = source_code[start_char:end_char]
        elements.append(
            {
                "type": element_type,
                "content": content,
                "start_char": start_char,
                "end_char": end_char
            }
        )
    for index, element in enumerate(elements):
        chunk = Chunk(
            chunk_id=index,
            content=element["content"],
            file_path=document.file_path,
            start_char=element["start_char"],
            end_char=element["end_char"],
            chunk_type=element["type"]
        )
        chunks.append(chunk)
    return chunks


def split_large_chunks(chunk: Chunk) -> list[Chunk]:
    my_list = []
    index = count()
    if len(chunk.content) <= CHUNK_SIZE:
        return [chunk]
    """i will start with 0 then it will got incremeneted by 2000
    ,and if we don't have 2000 in the next iteration will get only
    the left characters"""
    for i in range(0, len(chunk.content), CHUNK_SIZE):
        sized_chunks = chunk.content[i:i + CHUNK_SIZE]
        new_chunk = Chunk(
            chunk_id=next(index),
            content=sized_chunks,
            file_path=chunk.file_path,
            start_char=chunk.start_char + i,
            end_char=chunk.start_char + i + len(sized_chunks),
            chunk_type=chunk.chunk_type
        )
        my_list.append(new_chunk)
    return my_list


#=========== Test ===========
file_paths = scan_files(path)
datas = read_file(file_paths)

for data in datas:
    if data.file_type == ".py":
        chunks = (chunk_python(data))
        out = split_large_chunks(chunks[0])
        print(out)
        break
