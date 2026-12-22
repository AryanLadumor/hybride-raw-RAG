from fastapi import FastAPI
from app.config import settings

app = FastAPI(
    title="Hybrid RAG API",
    version="1.0.0"
)


@app.get("/")
def root():
    return {"message": "Hybrid RAG API is running"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "embedding_model": settings.embedding_model,
        "embedding_dimensions": settings.embedding_dimensions
    }