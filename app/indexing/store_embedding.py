from pathlib import Path
from uuid import uuid5, NAMESPACE_URL

from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct
)

from app.config import settings
from app.shared.qdrant_client import client


def create_collection():
    if not client.collection_exists(
        collection_name=settings.embedding_collection
    ):
        client.create_collection(
            collection_name=settings.embedding_collection,
            vectors_config=VectorParams(
                size=settings.embedding_dimensions,
                distance=Distance.COSINE
            )
        )


def store_embedding(
    file_path: Path,
    embeddings: list[list[float]],
    chunks: list[str]
):
    if len(embeddings) != len(chunks):
        raise ValueError("Embedding and chunk count mismatch")

    points = []

    for idx, chunk in enumerate(chunks):

        point_id = str(
            uuid5(
                NAMESPACE_URL,
                f"{file_path.name}:{idx}"
            )
        )

        point = PointStruct(
            id=point_id,
            vector=embeddings[idx],
            payload={
                "text": chunk,
                "filePath": file_path.name,
                "paragraphIndex": idx + 1
            }
        )

        points.append(point)

    if not points:
        return

    client.upsert(
        collection_name=settings.embedding_collection,
        points=points,
        wait=True
    )