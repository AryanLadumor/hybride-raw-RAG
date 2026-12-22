import logging
from threading import Lock
from uuid import NAMESPACE_URL, uuid4, uuid5

from qdrant_client.models import Distance, PointStruct, VectorParams

from app.config import settings
from app.indexing.chunk_document import chunk_document
from app.indexing.upload_corpus import UploadedCorpus
from app.shared.create_embedding import create_embedding


MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_CHUNK_CHARS = 2000
EMBEDDING_BATCH_SIZE = 16
upload_lock = Lock()
logger = logging.getLogger(__name__)


class UploadValidationError(ValueError):
    pass


def split_uploaded_text(text: str) -> list[str]:
    # Preserve paragraphs, but split very long ones to keep embeddings bounded.
    chunks = []
    for paragraph in chunk_document(text):
        while len(paragraph) > MAX_CHUNK_CHARS:
            cut = paragraph.rfind(" ", 0, MAX_CHUNK_CHARS + 1)
            if cut < MAX_CHUNK_CHARS // 2:
                cut = MAX_CHUNK_CHARS
            chunks.append(paragraph[:cut].strip())
            paragraph = paragraph[cut:].strip()
        if paragraph:
            chunks.append(paragraph)
    return chunks


def validate_upload(name: str, raw: bytes) -> list[str]:
    if not name or not name.lower().endswith(".txt") or len(name) > 255 or any(c in name for c in ("/", "\\", "\0")) or any(ord(c) < 32 for c in name):
        raise UploadValidationError("Choose a .txt file with a valid filename.")
    if len(raw) > MAX_FILE_BYTES:
        raise UploadValidationError("Each file must be 10 MB or smaller.")
    try:
        text = raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")
    except UnicodeDecodeError:
        raise UploadValidationError("Save the text file as UTF-8 or UTF-16 before uploading.") from None
    if "\0" in text:
        raise UploadValidationError("The file does not contain valid plain text.")
    chunks = split_uploaded_text(text)
    if not chunks:
        raise UploadValidationError("The file is empty.")
    return chunks


def index_upload(name: str, raw: bytes, corpus: UploadedCorpus | None = None) -> dict:
    chunks = validate_upload(name, raw)
    corpus = corpus or UploadedCorpus()

    with upload_lock:
        if corpus.contains_filename(name):
            raise UploadValidationError("A document with this filename is already indexed. Rename the file to upload a different version.")

        from app.shared.qdrant_client import client

        collection = corpus.collection_name()
        if not client.collection_exists(collection_name=collection):
            client.create_collection(collection_name=collection,
                                     vectors_config=VectorParams(size=settings.embedding_dimensions, distance=Distance.COSINE))

        document_id = uuid4().hex
        attempted_ids = []
        try:
            for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
                batch = chunks[start:start + EMBEDDING_BATCH_SIZE]
                embeddings = create_embedding(batch, purpose="document")
                if len(embeddings) != len(batch):
                    raise ValueError("Embedding count mismatch")
                points = []
                for offset, (text, vector) in enumerate(zip(batch, embeddings), start=start + 1):
                    point_id = str(uuid5(NAMESPACE_URL, f"{document_id}:{offset}"))
                    attempted_ids.append(point_id)
                    points.append(PointStruct(id=point_id, vector=vector, payload={
                        "uploadId": document_id, "filePath": name, "paragraphIndex": offset, "text": text,
                    }))
                client.upsert(collection_name=collection, points=points, wait=True)

            # Publish the sparse index only after all dense batches have succeeded.
            corpus.add_document(document_id, name, len(raw), chunks)
        except Exception:
            # Best-effort rollback; uncommitted vectors are also excluded at query time.
            for start in range(0, len(attempted_ids), EMBEDDING_BATCH_SIZE):
                try:
                    client.delete(collection_name=collection, points_selector=attempted_ids[start:start + EMBEDDING_BATCH_SIZE], wait=True)
                except Exception as exc:
                    logger.warning("Vector cleanup failed: %s", type(exc).__name__)
            raise

    return {"name": name, "byte_count": len(raw), "chunk_count": len(chunks)}
