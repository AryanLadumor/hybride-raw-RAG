import math
from collections import Counter

from app.config import DOCUMENT_PATHS
from app.indexing.chunk_document import chunk_document
from app.indexing.load_document import load_document
from app.querying.tokenisation import tokenize_for_bm25


def retrieve_bm25(query: str, limit: int = 3) -> list[dict]:
    # Deduplicate query terms, preserving their original order.
    query_terms = list(dict.fromkeys(tokenize_for_bm25(query)))
    if not query_terms or limit <= 0:
        return []

    # Each paragraph is one document in the BM25 corpus.
    chunks = []
    for file_path in DOCUMENT_PATHS:
        paragraphs = chunk_document(load_document(file_path))

        for index, text in enumerate(paragraphs, start=1):
            tokens = tokenize_for_bm25(text)
            chunks.append({
                "payload": {
                    "text": text,
                    "filePath": file_path.name,
                    "paragraphIndex": index,
                },
                "term_counts": Counter(tokens),
                "length": len(tokens),
            })

    # Corpus statistics: number of paragraphs and average token length.
    n = len(chunks)
    if n == 0:
        return []

    avgdl = sum(chunk["length"] for chunk in chunks) / n
    if avgdl == 0:
        return []

    # IDF depends on how many distinct paragraphs contain each query term.
    term_weights = {}
    for term in query_terms:
        df = sum(1 for chunk in chunks if term in chunk["term_counts"])
        term_weights[term] = math.log(1 + (n - df + 0.5) / (df + 0.5))

    k1 = 1.2
    b = 0.75
    results = []

    for chunk in chunks:
        score = 0.0
        dl = chunk["length"]
        length_norm = 1 - b + b * (dl / avgdl)

        for term, idf in term_weights.items():
            tf = chunk["term_counts"][term]
            if tf == 0:
                continue

            score += idf * (tf * (k1 + 1)) / (tf + k1 * length_norm)

        if score > 0:
            # Same result format as dense retrieval, ready for RRF.
            results.append({"payload": chunk["payload"], "score": score})

    return sorted(results, key=lambda result: result["score"], reverse=True)[:limit]
