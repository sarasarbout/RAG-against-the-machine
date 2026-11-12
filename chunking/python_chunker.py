from ingestion.file_loader import read_file, Data
from ingestion.file_scanner import scan_files
from chunking.chunk import Chunk
import ast
from pathlib import Path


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


def chunking_python(chunks: list[Chunk]):
    all_chunks: list[Chunk] = []
    total_len = 0
    for chunk in chunks:
        total_len += len(chunk.content)
        if total_len < CHUNK_SIZE:
            all_chunks.append(chunk.content)
            print("=======================================", total_len)
        elif total_len == CHUNK_SIZE:
            break
    # print(chunk.content)
    return all_chunks


file_paths = scan_files(path)
datas = read_file(file_paths)

for data in datas:
    if data.file_type == ".py":
        chunks = (chunk_python(data))
        chunnk = chunking_python(chunks)
        print(chunnk)
        break
