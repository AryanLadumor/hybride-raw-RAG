from pathlib import Path


def load_document(file_path: Path) -> str:
    return file_path.read_text(encoding="utf-8")