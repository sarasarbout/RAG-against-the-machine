from pathlib import Path
from src.ingestion.file_loader import Data
from src.chunking.chunk import Chunk
from pydantic import BaseModel
from itertools import count


index = count()
path = Path(__file__).resolve().parents[2] / "data" / "raw" / "vllm-0.10.1"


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


class MarkdownChunker:
    def __init__(
        self, max_chunk_size: int = 2000, overlap_size: int = 200
    ):
        if max_chunk_size <= 0:
            raise ValueError("max_chunk_size must be positive!")
        if overlap_size < 0 or overlap_size >= max_chunk_size:
            raise ValueError(
                "overlap_size must be smaller than max_chunk_size"
            )
        self.max_chunk_size = max_chunk_size
        self.overlap_size = overlap_size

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
                            ("# ", "## ", "### ", "#### ", "##### ", "###### ")
                        )
                    ):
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

    def extract_sections(
        self, data: Data, headings: list[Heading]
    ) -> list[Section]:

        sections: list[Section] = []

        for i, heading in enumerate(headings):

            start_char = heading.start_char
            end_char = len(data.content)

            if i + 1 < len(headings):
                end_char = headings[i + 1].start_char

            section_content = data.content[start_char:end_char]

            section = Section(
                title=heading.Heading,
                level=heading.level,
                content=section_content,
                start_char=start_char,
                end_char=end_char
            )

            sections.append(section)

        return sections

    def split_sections(self, sections: list[Section]):
        return sections

    def markdown_chunks(
        self,
        sections: list[Section],
        file_path: Path
    ) -> list[Chunk]:

        heading_stack: list[Section] = []
        chunks: list[Chunk] = []

        for section in sections:
            offset = 0

            while heading_stack and heading_stack[-1].level >= section.level:
                heading_stack.pop()

            heading_stack.append(section)

            parent_heading_text = "\n".join(
                item.title.strip()
                for item in heading_stack[:-1]
            )

            if parent_heading_text:
                enriched_content = (
                    parent_heading_text + "\n\n" + section.content
                )
            else:
                enriched_content = section.content

            while offset < len(enriched_content):
                end = min(
                    offset + self.max_chunk_size, len(enriched_content)
                )

                if end < len(enriched_content):
                    newline_position = enriched_content.rfind(
                        "\n", offset, end
                    )
                    if newline_position > offset:
                        end = newline_position + 1

                sized_chunk = enriched_content[offset:end]

                chunk = Chunk(
                    chunk_id=1,
                    content=sized_chunk,
                    file_path=file_path,
                    start_char=section.start_char + offset,
                    end_char=section.start_char + end,
                    chunk_type="markdown"
                )

                chunks.append(chunk)

                if end == len(enriched_content):
                    break

                desired_offset = end - self.overlap_size
                newline_position = enriched_content.rfind(
                    "\n", 0, desired_offset
                )

                if newline_position > offset:
                    new_offset = newline_position + 1
                else:
                    new_offset = desired_offset

                offset = max(offset + 1, new_offset)

        return chunks


Markdown = MarkdownChunker


# # ======= Test ========
# def main():

#     file_paths = scan_files(path)
#     datas = read_file(file_paths)

#     obj = Markdown()

#     all_chunks: list[Chunk] = []

#     for data in datas:

#         if data.file_type != ".md":
#             continue

#         headings = obj.extract_headings(data)

#         sections = obj.extract_sections(data, headings)

#         sections = obj.split_sections(sections)

#         chunks = obj.markdown_chunks(
#             sections,
#             Path(data.file_path)
#         )

#         all_chunks.extend(chunks)

#     print("\n========== FINAL RESULTS ==========")
#     print(f"Total Markdown chunks: {len(all_chunks)}")

#     print(all_chunks)


# if __name__ == "__main__":
#     main()
