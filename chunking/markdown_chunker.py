from ingestion.file_scanner import scan_files
from pathlib import Path
from ingestion.file_loader import read_file, Data
from chunking.chunk import Chunk
from pydantic import BaseModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]
path = PROJECT_ROOT / "vllm-0.10.2"
CHUNK_SIZE = 2000


class Heading(BaseModel):
    Heading: str
    level: int
    start_char: int
    end_char: int


def extract_headings(data: Data):
    source_content = data.content
    lines = source_content.splitlines(keepends=True)
    headings: list[Heading] = []
    level1 = "# "
    level2 = "## "
    level3 = "### "
    level4 = "#### "
    level5 = "##### "
    level6 = "###### "
    start_char = 0
    end_char = 0
    current_position = 0
    heading_level = 0
    if data.file_type == ".md":
        for line in lines:
            start_char = current_position
            if (
                line.startswith((level1, level2, level3, level4, level5, level6))
            ):
                if line.startswith(level1):
                    heading_level = 1
                elif line.startswith(level2):
                    heading_level = 2
                elif line.startswith(level3):
                    heading_level = 3
                elif line.startswith(level4):
                    heading_level = 4
                elif line.startswith(level5):
                    heading_level = 5
                elif line.startswith(level6):
                    heading_level = 6
                end_char = start_char + len(line)
                sub_heading = Heading(
                    Heading=line,
                    level=heading_level,
                    start_char=start_char,
                    end_char=end_char
                )
                headings.append(sub_heading)
            current_position += len(line)
    return headings


def markdown_chunking(datas):
    sub_chunks: list[Chunk] = []
    for data in datas:
        if data.file_type == ".md":
            if len(data.content) <= CHUNK_SIZE:
                return data
            else:
                sub_chunks = Chunk(
                    chunk_id=1,
                    content=data.content[0:2000],
                    file_path=data.file_path,
                    start_char=1,
                    end_char=100,
                    chunk_type="markdown"
                )
                # print(len(sub_chunks))
                return sub_chunks


file_paths = scan_files(path)
datas = read_file(file_paths)
for data in datas:
    if data.file_type == ".md":
        print(extract_headings(data))
