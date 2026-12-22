import argparse
import sys

from app.querying.build_context import build_context
from app.querying.generate_response import check_model, generate_response
from app.querying.retrieval.retrieve_bm25 import retrieve_bm25
from app.querying.rrf import rrf
from app.shared.create_embedding import create_embedding


def run_query(question: str) -> dict:
    question = question.strip()
    if not question:
        raise ValueError("Question must not be empty")

    # Delay the Qdrant client initialization until a query actually runs.
    from app.querying.retrieval.retrieve_chunks import retrieve_chunks

    query_vector = create_embedding([question], purpose="query")[0]
    dense_chunks = retrieve_chunks(query_vector)
    bm25_chunks = retrieve_bm25(question)
    fused_chunks = rrf([dense_chunks, bm25_chunks])

    context = build_context(fused_chunks)
    answer = generate_response(question, context)

    # Keep the structured source data alongside the generated answer.
    return {"answer": answer, "sources": fused_chunks}


def main():
    parser = argparse.ArgumentParser(description="Query the Hybrid RAG pipeline")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--check-model", action="store_true")
    args = parser.parse_args()

    if not args.check_model and not args.question:
        parser.error("provide a question or --check-model")

    try:
        if args.check_model:
            print(f"Gemini model available: {check_model()}")
            return

        result = run_query(args.question)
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
