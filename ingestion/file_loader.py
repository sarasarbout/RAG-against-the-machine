from pathlib import Path
from file_scanner import scan_files
from pydantic import BaseModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]
path = PROJECT_ROOT / "vllm-0.10.1"

"""encoding defines how Python translatesbytes stored in a file
into readable text."""

class Data(BaseModel):
    content: str
    file_path: str
    file_type: str

def read_file(file_paths:list[Path]) -> list[Data]:
    documents: list[Data] = []
    content = []
    for file_path in file_paths:
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                content = file.read()
                document = Data(
                    content=content,
                    file_path=str(file_path),
                    file_type=str(file_path.suffix)
                )
                documents.append(document)
        except (UnicodeEncodeError) as f:
            print(f"Unexcpected unicode error: {f}")
    return documents

files_paths = scan_files(path)
print(read_file(files_paths))