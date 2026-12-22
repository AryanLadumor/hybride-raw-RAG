def rrf(result_lists: list[list[dict]], limit: int = 3) -> list[dict]:
    """Combine ranked retrieval results using Reciprocal Rank Fusion."""
    if limit <= 0:
        return []

    c = 60
    fused_chunks = {}

    for results in result_lists:
        seen = set()

        # Each ranked list starts at rank 1, not rank 0.
        for rank, result in enumerate(results, start=1):
            payload = result["payload"]
            key = (payload["filePath"], payload["paragraphIndex"])

            # Count a paragraph at most once per retrieval list.
            if key in seen:
                continue
            seen.add(key)

            if key not in fused_chunks:
                fused_chunks[key] = {
                    "payload": payload.copy(),
                    "score": 0.0,
                }

            # RRF uses rank, not the original cosine or BM25 score.
            fused_chunks[key]["score"] += 1 / (c + rank)

    return sorted(
        fused_chunks.values(),
        key=lambda result: result["score"],
        reverse=True,
    )[:limit]
