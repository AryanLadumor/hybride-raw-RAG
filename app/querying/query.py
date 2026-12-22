import argparse
import sys

from app.querying.build_context import build_context
from app.querying.generate_response import check_model, generate_response
from app.querying.generate_response import INSUFFICIENT_EVIDENCE
from app.indexing.upload_corpus import UploadedCorpus
from app.querying.retrieval.retrieve_uploaded_chunks import retrieve_uploaded_chunks
from app.querying.retrieval.retrieve_bm25 import retrieve_bm25
from app.querying.rrf import rrf
from app.shared.create_embedding import create_embedding


def run_query(question: str, scope: str = "uploads") -> dict:
    question = question.strip()
    if not question:
        raise ValueError("Question must not be empty")

    if scope == "uploads":
        corpus = UploadedCorpus()
        if not corpus.has_documents():
            return {"answer": INSUFFICIENT_EVIDENCE, "sources": []}
        query_vector = create_embedding([question], purpose="query")[0]
        dense_chunks = retrieve_uploaded_chunks(query_vector, corpus)
        bm25_chunks = corpus.retrieve_bm25(question)
    elif scope == "samples":
        # Preserve the original sample-corpus learning workflow separately.
        from app.querying.retrieval.retrieve_chunks import retrieve_chunks
        query_vector = create_embedding([question], purpose="query")[0]
        dense_chunks = retrieve_chunks(query_vector)
        bm25_chunks = retrieve_bm25(question)
    else:
        raise ValueError("Unknown document scope")
    fused_chunks = rrf([dense_chunks, bm25_chunks])

    context = build_context(fused_chunks)
    answer = generate_response(question, context)

    # Keep the structured source data alongside the generated answer.
    return {"answer": answer, "sources": fused_chunks}


def main():
    parser = argparse.ArgumentParser(description="Query the Hybrid RAG pipeline")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--check-model", action="store_true")
    parser.add_argument("--samples", action="store_true", help="Query the original indexed sample documents")
    args = parser.parse_args()

    if not args.check_model and not args.question:
        parser.error("provide a question or --check-model")

    try:
        if args.check_model:
            print(f"Gemini model available: {check_model()}")
            return

        result = run_query(args.question, scope="samples" if args.samples else "uploads")
        print(f"\nAnswer:\n{result['answer']}")
        print("\nRetrieved sources:")
        for source in result["sources"]:
            payload = source["payload"]
            print(f"{payload['filePath']} | Para {payload['paragraphIndex']} | RRF: {source['score']:.6f}")
    except Exception as exc:
        # Do not print raw provider exceptions, which can contain request data.
        print(f"Request failed: {type(exc).__name__}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
