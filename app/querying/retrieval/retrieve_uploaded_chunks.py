from app.indexing.upload_corpus import UploadedCorpus


def retrieve_uploaded_chunks(embedding: list[float], corpus: UploadedCorpus, limit: int = 3) -> list[dict]:
    if limit <= 0 or not corpus.has_documents():
        return []

    from app.shared.qdrant_client import client

    results = []
    collection = corpus.collection_name()
    page_size = max(20, limit)
    offset = 0
    while len(results) < limit:
        page = client.query_points(collection_name=collection, query=embedding, with_payload=True,
                                   with_vectors=False, limit=page_size, offset=offset).points
        for point in page:
            payload = point.payload or {}
            document_id, ordinal = payload.get("uploadId"), payload.get("paragraphIndex")
            if not isinstance(document_id, str) or not isinstance(ordinal, int):
                continue
            # Do not expose orphaned vectors if an upload failed before SQLite committed.
            local_payload = corpus.chunk_payload(document_id, ordinal)
            if local_payload is not None:
                results.append({"payload": local_payload, "score": point.score})
                if len(results) == limit:
                    break
        if len(page) < page_size:
            break
        offset += len(page)
    return results
