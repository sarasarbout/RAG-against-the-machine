import hashlib
from pathlib import Path


def get_file_hash(file_path: Path) -> str:
    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(4096), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


file_path = Path("test_file.txt")

file_path.write_text("Hello RAG!", encoding="utf-8")

first_hash = get_file_hash(file_path)

print("First fingerprint:", first_hash)

# file_path.write_text("Hello Sara Sarbout Incremental Indexing!", encoding="utf-8")

second_hash = get_file_hash(file_path)

print("Second fingerprint:", second_hash)

print("Are they identical?", first_hash == second_hash)