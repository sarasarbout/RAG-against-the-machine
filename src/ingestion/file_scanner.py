from pathlib import Path


supported_extensions = [".py", ".md"]


class FileScanner:
    def scan_files(self, path: Path) -> list[Path]:
        
        discovered_files: list[Path] = []
        if not path.is_dir():
            raise FileNotFoundError(f"folder not found: {path}")

        """rglob("*") it's a wildcard(any filename or extension),
                that searches through the folder and its subfolders"""
        for file_path in path.rglob("*"):
            if file_path.suffix in supported_extensions:
                discovered_files.append(file_path)
        return discovered_files


def scan_files(path: Path) -> list[Path]:
    return FileScanner().scan_files(path)
