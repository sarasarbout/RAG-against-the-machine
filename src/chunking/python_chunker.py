from src.chunking.chunk import Chunk
import ast
from typing import TypedDict
from src.ingestion.file_loader import Data, FileLoader
from src.ingestion.file_scanner import FileScanner
from pathlib import Path
from itertools import count
import tokenize
import io
from src.chunking.markdown_chunker import MarkdownChunker

indexer = count()

path = Path(__file__).resolve().parents[2] / "data" / "raw" / "vllm-0.10.1"
CHUNK_SIZE = 2000
OVERLAP_SIZE = 200

file = path / "file.py"


class ChunkElement(TypedDict):
    type: str
    content: str
    start_char: int
    end_char: int


class PythonChunker:
    def __init__(
        self, max_chunk_size: int = 2000,
        overlap_size: int = 200
    ):
        if max_chunk_size <= 0:
            raise ValueError("max_chunk_size must be a positive value")
        if overlap_size < 0 or overlap_size >= max_chunk_size:
            raise ValueError(
                "overlap_size must be >= 0 and smaller than max_chunk_size"
            )
        self.max_chunk_size = max_chunk_size
        self.overlap_size = overlap_size

    def extract_comments(
            self, document: Data,
            chunks: list[Chunk]
    ) -> list[Chunk]:
        source_code = document.content
        lines = source_code.splitlines(keepends=True)
        comments: list[Chunk] = []
        """StringIO is a tool that allows us to work with
        strings as if they were files"""
        tokens = tokenize.generate_tokens(io.StringIO(source_code).readline)
        for token in tokens:
            if token.type == tokenize.COMMENT:
                is_inside = False
                start_line = token.start[0]
                start_column = token.start[1]
                end_line = token.end[0]
                end_column = token.end[1]
                """Offsets are zero-based; line numbers are one-based."""
                start_char = sum(
                    len(line) for line in lines[:start_line - 1]
                ) + start_column
                end_char = sum(
                    len(line) for line in lines[:end_line - 1]
                ) + end_column
                for chunk in chunks:
                    if (
                        chunk.start_char <= start_char and
                        chunk.end_char >= end_char
                    ):
                        is_inside = True
                        break
                if not is_inside:
                    comment = Chunk(
                            chunk_id=next(indexer),
                            content=token.string,
                            file_path=Path(document.file_path),
                            start_char=start_char,
                            end_char=end_char,
                            chunk_type="comment"
                        )
                    comments.append(comment)
        return comments

    def chunk_python(self, document: Data) -> list[Chunk]:
        if document.file_type != ".py":
            raise ValueError("Expected a Python document!")

        source_code = document.content
        tree = ast.parse(source_code)
        lines = source_code.splitlines(keepends=True)
        elements: list[ChunkElement] = []
        chunks = []

        """Asynchronous (AsyncFunctionDef are the functions that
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
                file_path=Path(document.file_path),
                start_char=element["start_char"],
                end_char=element["end_char"],
                chunk_type=element["type"]
            )
            chunks.append(chunk)
        return chunks

    def split_large_chunks(self, chunk: Chunk) -> list[Chunk]:
        if len(chunk.content) <= self.max_chunk_size:
            return [chunk]

        chunks: list[Chunk] = []
        offset = 0

        while offset < len(chunk.content):

            end = min(offset + self.max_chunk_size,  len(chunk.content))

            """If this isn't the last chunk, try to find a newline"""
            if end < len(chunk.content):
                newline_position = chunk.content.rfind("\n", offset, end)

                if newline_position != -1:
                    end = newline_position + 1

            sized_chunk = chunk.content[offset:end]
            new_chunk = Chunk(
                chunk_id=1,
                content=sized_chunk,
                file_path=chunk.file_path,
                start_char=chunk.start_char + offset,
                end_char=chunk.start_char + end,
                chunk_type=chunk.chunk_type
            )

            chunks.append(new_chunk)

            if len(chunk.content) == end:
                break
            desired_offset = end - self.overlap_size
            newline_position = chunk.content.rfind("\n", 0, desired_offset)
            if newline_position != -1:
                new_offset = newline_position + 1
            else:
                new_offset = offset
            offset = max(offset + 1, new_offset)

        return chunks

    def combine_all(
        self, comments: list[Chunk], final_chunks: list[Chunk]
    ) -> list[Chunk]:
        combined = final_chunks + comments
        all_chunks = sorted(combined, key=lambda chunk: chunk.start_char)
        return all_chunks

# =========== Test ===========
    def main(self, max_chunk_size: int = 2000) -> list[Chunk]:
        file_paths = FileScanner().scan_files(path)
        datas = FileLoader().read_file(file_paths)

        obj1 = PythonChunker(max_chunk_size=max_chunk_size)
        obj2 = MarkdownChunker(max_chunk_size=max_chunk_size)

        python_chunks: list[Chunk] = []
        markdown_chunks: list[Chunk] = []

        for data in datas:
            if data.file_type == ".py":
                chunks = obj1.chunk_python(data)

                comments = obj1.extract_comments(data, chunks)
                final_chunks = []

                for chunk in chunks:
                    out = obj1.split_large_chunks(chunk)
                    final_chunks.extend(out)

                python_chunks.extend(
                    obj1.combine_all(comments, final_chunks)
                )

            elif data.file_type == ".md":
                headings = obj2.extract_headings(data)
                sections = obj2.extract_sections(data, headings)
                sections = obj2.split_sections(sections)

                chunks = obj2.markdown_chunks(
                    sections,
                    Path(data.file_path)
                )

                markdown_chunks.extend(chunks)
        global_chunks = python_chunks + markdown_chunks

        for chunk_id, chunk in enumerate(global_chunks):
            chunk.chunk_id = chunk_id

        return global_chunks


Python = PythonChunker
