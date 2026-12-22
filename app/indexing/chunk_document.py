import re


def chunk_document(text: str) -> list[str]:
    chunks = re.split(r"\r?\n\s*\r?\n", text)

    return [
        chunk.strip()
        for chunk in chunks
        if chunk.strip()
    ]