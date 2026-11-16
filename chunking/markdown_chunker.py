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


def extract_headings(data: Data) -> list[Heading]:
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
    inside_code_block = False
    fence_char = None
    if data.file_type == ".md":
        for line in lines:
            stripped_line = line.lstrip()
            if stripped_line.startswith(("```", "~~~")):
                current_fence = stripped_line[0]
                if not inside_code_block:
                    inside_code_block = True
                    fence_char = current_fence
                elif current_fence == fence_char:
                    inside_code_block = False
                    fence_char = None
            elif not inside_code_block:
                start_char = current_position
                if (
                    stripped_line.startswith(
                        ("# ", "## ", "### ", "#### ", "##### ", "###### "))):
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


def markdown_chunking(datas) -> list[Chunk]:
    sub_chunks: list[Chunk] = []
    chunk_id = 0

    for data in datas:
        if data.file_type != ".md":
            continue

        content = data.content
        current_position = 0

        while current_position < len(content):
            start_char = current_position
            end_char = content.rfind("\n", start_char, start_char + CHUNK_SIZE + 1)
            if end_char == -1:
                end_char = min(start_char + CHUNK_SIZE, len(content))
            else:
                end_char += 1
            chunk = Chunk(
                chunk_id=chunk_id,
                content=content[start_char:end_char],
                file_path=data.file_path,
                start_char=start_char,
                end_char=end_char,
                chunk_type="markdown"
            )

            sub_chunks.append(chunk)
            chunk_id += 1
            current_position = end_char

    return sub_chunks


def combine_all(headings: list[Heading], content: list[Chunk]):
    # well = []
    # total_len = 0
    # for c in content:
    #     total_len += len(c.content)
    #     well.append(c)
    # if total_len <= CHUNK_SIZE:
    #     return well
    # else:
    #     print("ggg")
    all = content + headings
    return all


file_paths = scan_files(path)
datas = read_file(file_paths)
for data in datas:
    if data.file_type == ".md":
        headings = (extract_headings(data))
content = (markdown_chunking(datas))

print(combine_all(headings, content))
