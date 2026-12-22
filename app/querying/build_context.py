def build_context(chunks: list[dict]) -> str:
    """Convert ranked retrieval results into reference passages for Gemini."""
    passages = []

    for chunk in chunks:
        payload = chunk["payload"]
        passages.append(
            f"File: {payload['filePath']} | Para {payload['paragraphIndex']}\n"
            f"{payload['text']}"
        )

    return "\n\n".join(passages)
