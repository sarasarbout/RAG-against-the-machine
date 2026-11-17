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


    def extract_sections(self, data: Data, headings: list[Heading]) -> list[Section]:
        sections: list[Section] = []

        for i, heading in enumerate(headings):
            start_char = heading.start_char
            end_char = len(data.content)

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



# ======= Test ========
def main():
    try:
        file_paths = scan_files(path)
        datas = read_file(file_paths)
        obj = Markdown()

        for data in datas:
            if data.file_type == ".md":
                headings = obj.extract_headings(data)
                sections = obj.extract_sections(data, headings)

        print(obj.split_sections(sections))
    except UnboundLocalError as e:
        print(f"Error : {e}")

main()
