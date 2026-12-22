from typing import Literal

import httpx

from app.config import settings


def create_embedding(texts: list[str],purpose: Literal["document", "query"] = "document") -> list[list[float]]:

    if not texts:
        raise ValueError("Texts must not be empty")

    prefix = (
        "search_query: "
        if purpose == "query"
        else "search_document: "
    )

    response = httpx.post(
        url=f"{settings.ollama_host}/api/embed",
        json={
            "model": settings.embedding_model,
            "input": [prefix + text for text in texts],
            "truncate": False
        },
        timeout=120.0
    )

    response.raise_for_status()

    embeddings = response.json()["embeddings"]

    if len(embeddings) != len(texts):
        raise ValueError("Embedding count mismatch")

    if any(
        len(vector) != settings.embedding_dimensions
        for vector in embeddings
    ):
        raise ValueError("Invalid embedding dimensions")

    return embeddings