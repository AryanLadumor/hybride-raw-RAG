from pathlib import Path

from app.config import DOCUMENT_PATHS
from app.indexing.load_document import load_document
from app.indexing.chunk_document import chunk_document
from app.shared.create_embedding import create_embedding
from app.indexing.store_embedding import (
    store_embedding,
    create_collection
)


def index_document(file_path: Path):
    text = load_document(file_path)

    chunks = chunk_document(text)
    
    if not chunks:
        return

    
    embeddings = create_embedding(chunks)
    
    store_embedding(
        file_path,
        embeddings,
        chunks
    )


    print(
        f"Indexed {len(chunks)} chunks "
        f"from {file_path.name}"
    )

    return chunks, embeddings

if __name__ == "__main__":
    create_collection()

    for file_path in DOCUMENT_PATHS:
        index_document(file_path)