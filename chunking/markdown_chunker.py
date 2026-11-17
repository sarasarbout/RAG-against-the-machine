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

class Section(BaseModel):
    title: str
    level: int
    content: str
    start_char: int
    end_char: int

class Markdown:

    def extract_headings(self, data: Data) -> list[Heading]:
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
                    if (
                        stripped_line.startswith(
                            ("# ", "## ", "### ", "#### ", "##### ", "###### "))):
                        if stripped_line.startswith(level1):
                            heading_level = 1
                        elif stripped_line.startswith(level2):
                            heading_level = 2
                        elif stripped_line.startswith(level3):
                            heading_level = 3
                        elif stripped_line.startswith(level4):
                            heading_level = 4
                        elif stripped_line.startswith(level5):
                            heading_level = 5
                        elif stripped_line.startswith(level6):
                            heading_level = 6
                        end_char = start_char + len(line)
                        sub_heading = Heading(
                            Heading=stripped_line,
                            level=heading_level,
                            start_char=start_char,
                            end_char=end_char
                        )
                        headings.append(sub_heading)
                    current_position += len(line)
                start_char = current_position

        return headings


    def markdown_chunking(self, datas) -> list[Chunk]:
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

    def extract_sections(self, data: Data, headings: list[Heading]) -> list[Section]:
        sections: list[Section] = []

        for i, heading in enumerate(headings):
            start_char = heading.start_char
            end_char = len(data.content)
            # if headings[i].level == 1:
            #     if len() <= CHUNK_SIZE:
            #         section = Section(
            #             title=heading.Heading.strip(),
            #             level=heading.level,
            #             content=data.content[start_char:end_char],
            #             start_char=start_char,
            #             end_char=end_char
            #         )
            #         sections.append()
                

            for next_heading in headings[i + 1:]:
                end_char = next_heading.start_char
                break

            section_content = data.content[start_char:end_char]

            section = Section(
                title=heading.Heading.strip(),
                level=heading.level,
                content=section_content,
                start_char=start_char,
                end_char=end_char
            ) 

            sections.append(section)

        return sections

    def split_sections(self, sections: list[Section]):
        organized = []
        for section in sections:
            if len(section.content) <= CHUNK_SIZE:
                organized.append(section)
        return organized


def main():
    file_paths = scan_files(path)
    datas = read_file(file_paths)
    obj = Markdown()

    for data in datas:
        if data.file_type == ".md":
            headings = obj.extract_headings(data)
            sections = obj.extract_sections(data, headings)
            # for section in sections:
            #     print("\n--------------------")
            #     print("Title:", section.title)
            #     print("Start:", section.start_char)
            #     print("End:", section.end_char)
            #     print("Length:", len(section.content))
            #     print("First 100 characters:", repr(section.content[:100]))
            #     print(
            #         "Matches original:",
            #         section.content == data.content[section.start_char:section.end_char]
            #     )
    print(obj.split_sections(sections))

main()
