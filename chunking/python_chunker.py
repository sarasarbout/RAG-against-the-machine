from ingestion.file_loader import read_file, Data
from ingestion.file_scanner import scan_files
from chunking.chunk import Chunk
import ast
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
path = PROJECT_ROOT / "vllm-0.10.1"


def chunk_python(document: Data) -> str:
    functions: list[str] = []
    if document.file_type != ".py":
        raise ValueError("Expected a Python document!")
    source_code = document.content
    tree = ast.parse(source_code)
    source_lines = source_code.splitlines()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            function_code = "\n".join(
                source_lines[node.lineno - 1: node.end_lineno]
            )
            functions.append(function_code)
    return functions


file_paths = scan_files(path)
datas = read_file(file_paths)

for data in datas:
    if data.file_type == ".py":
        print(chunk_python(data))
        break
