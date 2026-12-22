from qdrant_client import QdrantClient

from app.config import settings


client = QdrantClient(
    url=settings.qdrant_host,
    api_key=settings.qdrant_api_key
)