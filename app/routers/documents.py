import logging

from fastapi import APIRouter, File, Query, UploadFile
from app.indexing.upload_corpus import UploadedCorpus
from app.indexing.upload_document import MAX_FILE_BYTES, UploadValidationError, index_upload


router = APIRouter(tags=["Documents"])
logger = logging.getLogger(__name__)


@router.get("/documents")
def list_documents(offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=100)):
    return UploadedCorpus().list_documents(offset, limit)


@router.post("/documents")
def upload_documents(files: list[UploadFile] = File(...)):
    # The browser sends files individually; API clients can submit small batches.
    if len(files) > 20:
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail="Upload at most 20 files per request.")

    indexed, failed = [], []
    corpus = UploadedCorpus()
    for file in files:
        name = file.filename or ""
        try:
            raw = file.file.read(MAX_FILE_BYTES + 1)
            indexed.append(index_upload(name, raw, corpus))
        except UploadValidationError as exc:
            failed.append({"name": name, "error": str(exc)})
        except Exception as exc:
            logger.warning("Document indexing failed: %s", type(exc).__name__)
            failed.append({"name": name, "error": "Indexing failed. Ensure Ollama and Qdrant are available, then retry."})
        finally:
            file.file.close()
    return {"indexed": indexed, "failed": failed}
