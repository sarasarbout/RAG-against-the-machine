from src.chunking.chunk import Chunk
import ast
from src.ingestion.file_loader import Data, read_file
from src.ingestion.file_scanner import scan_files
from pathlib import Path
from itertools import count
import tokenize
import io
from src.chunking.markdown_chunker import Markdown

indexer = count()

path = Path(__file__).resolve().parents[2] / "vllm-0.10.2"
CHUNK_SIZE = 2000
OVERLAP_SIZE = 200

file = path / "file.py"


def extract_comments(document: Data, chunks: list[Chunk]) -> list[Chunk]:
    source_code = document.content
    lines = source_code.splitlines(keepends=True)
    comments: list[Chunk] = []
    """StringIO is a tool that allows us to work with strings as if they were files"""
    tokens = tokenize.generate_tokens(io.StringIO(source_code).readline)
    for token in tokens:
        if token.type == tokenize.COMMENT:
            is_inside = False
            start_line = token.start[0]
            start_column = token.start[1]
            end_line = token.end[0]
            end_column = token.end[1]
            """source_code is a string that start from 0 that's why we use -1"""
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
                        file_path=document.file_path,
                        start_char=start_char,
                        end_char=end_char,
                        chunk_type="comment"
                    )
                comments.append(comment)
    return comments


def chunk_python(document: Data) -> list[Chunk]:
    if document.file_type != ".py":
        raise ValueError("Expected a Python document!")

    source_code = document.content
    tree = ast.parse(source_code)
    lines = source_code.splitlines(keepends=True)
    elements = []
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
            chunk_id=next(indexer),
            content=element["content"],
            file_path=document.file_path,
            start_char=element["start_char"],
            end_char=element["end_char"],
            chunk_type=element["type"]
        )
        chunks.append(chunk)
    return chunks

def split_large_chunks(chunk: Chunk) -> list[Chunk]:
    if len(chunk.content) <= CHUNK_SIZE:
        return [chunk]

    my_list: list[Chunk] = []
    offset = 0

    while offset < len(chunk.content):

        end = min(offset + CHUNK_SIZE, len(chunk.content))

        # If this isn't the last chunk, try to find a newline
        if end < len(chunk.content):
            newline_position = chunk.content.rfind("\n", offset, end)

            if newline_position != -1:
                # Include the newline in the current chunk
                end = newline_position + 1

        sized_chunk = chunk.content[offset:end]
        new_chunk = Chunk(
            chunk_id=next(indexer),
            content=sized_chunk,
            file_path=chunk.file_path,
            start_char=chunk.start_char + offset,
            end_char=chunk.start_char + end,
            chunk_type=chunk.chunk_type
        )

        my_list.append(new_chunk)

        # Continue exactly where the previous chunk stopped
        if len(chunk.content) == end:
            break
        desired_offset = end - OVERLAP_SIZE
        newline_position = chunk.content.rfind("\n", 0, desired_offset)
        if newline_position != -1:
            new_offset = newline_position + 1
        else:
            new_offset = offset
        offset = max(offset + 1, new_offset)

    return my_list

def combine_all(comments: list[Chunk], final_chunks: list[Chunk]) -> list[Chunk]:
    combined = final_chunks + comments
    all_chunks = sorted(combined, key=lambda chunk: chunk.start_char)
    return all_chunks


# =========== Test ===========
def main():
    file_paths = scan_files(path)
    datas = read_file(file_paths)
    for data in datas:
        if data.file_type == ".py":
            chunks = chunk_python(data)

            comments = extract_comments(data, chunks)
            final_chunks = []

            for chunk in chunks:
                out = split_large_chunks(chunk)
                final_chunks.extend(out)

            all_chunks = (combine_all(comments, final_chunks))
            for new_id , chunk in enumerate(all_chunks):
                chunk.chunk_id = new_id
            print(all_chunks)
        elif data.file_type == ".md":
            obj = Markdown()

            all_chunks: list[Chunk] = []

            for data in datas:

                if data.file_type != ".md":
                    continue

                headings = obj.extract_headings(data)

                sections = obj.extract_sections(data, headings)

                sections = obj.split_sections(sections)

                chunks = obj.markdown_chunks(
                    sections,
                    Path(data.file_path)
                )

                all_chunks.extend(chunks)

            print("\n========== MARKDOWN ==========")
            print(f"Total Markdown chunks: {len(all_chunks)}")

            print(all_chunks)

if __name__ == "__main__":
    main()