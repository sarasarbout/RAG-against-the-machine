from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
path = PROJECT_ROOT / "vllm-0.10.1"
supported_extensions = [".py", ".md", ".yml", ".yaml"]

def scan_files(path: Path) -> list[Path]:
    """rglob("*") searches through the folder and its subfolders"""
    discovered_files: list[Path] = []
    if not path.is_dir():
        raise FileNotFoundError(f"folder not found: {path}")
    
    for file_path in path.rglob("*"):
        if file_path.suffix in supported_extensions:
            discovered_files.append(file_path)
    return discovered_files


print(scan_files(path))
