from fastapi import FastAPI
from fastapi.responses import FileResponse
from pathlib import Path
from app.config import settings
from app.routers.query import router as query_router
from app.routers.documents import router as documents_router

app = FastAPI(
    title="Hybrid RAG API",
    version="1.0.0"
)

app.include_router(query_router)
app.include_router(documents_router)


@app.get("/demo", include_in_schema=False)
def demo():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/")
def root():
    return demo()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "embedding_model": settings.embedding_model,
        "embedding_dimensions": settings.embedding_dimensions
    }
