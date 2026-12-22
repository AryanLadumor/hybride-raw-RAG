from app.config import settings
from app.shared.qdrant_client import client


def retrieve_chunks(
    embedding: list[float],
    limit: int = 3
) -> list[dict]:

    response = client.query_points(
        collection_name=settings.embedding_collection,
        query=embedding,
        with_payload=True,
        with_vectors=False,
        limit=limit
    )

    return [
        {
            "payload": point.payload,
            "score": point.score
        }
        for point in response.points
    ]