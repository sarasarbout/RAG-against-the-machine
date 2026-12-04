from pathlib import Path
from pydantic import BaseModel


"""encoding defines how Python translates bytes stored in a file
into readable text."""


class Data(BaseModel):
    content: str
    file_path: str
    file_type: str


class FileLoader:
    def read_file(self, file_paths: list[Path]) -> list[Data]:
        documents: list[Data] = []
        content = []
        for file_path in file_paths:
            try:
                """encoding is the process of converting text into bytes,
                that the computer can store and understand,
                (utf-8): UTF-8 supports virtually all writing systems in the world,
                including Arabic, English, Chinese, and many others."""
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


def read_file(file_paths: list[Path]) -> list[Data]:
    return FileLoader().read_file(file_paths)
