import sys
import unittest

from app.querying.rrf import rrf


def result(file_path: str, paragraph_index: int, score: float) -> dict:
    return {
        "payload": {
            "text": f"Paragraph {paragraph_index} of {file_path}",
            "filePath": file_path,
            "paragraphIndex": paragraph_index,
        },
        "score": score,
    }


class RRFTests(unittest.TestCase):
    def test_fusion_and_rank_scores(self):
        dense = [result("musk.txt", 1, 0.94), result("musk.txt", 2, 0.88)]
        sparse = [result("musk.txt", 2, 8.5), result("sam.txt", 1, 6.2)]
        fused = rrf([dense, sparse])

        self.assertEqual(len(fused), 3)
        self.assertEqual(fused[0]["payload"]["paragraphIndex"], 2)
        self.assertAlmostEqual(fused[0]["score"], 1 / 62 + 1 / 61)
        self.assertAlmostEqual(fused[1]["score"], 1 / 61)
        self.assertAlmostEqual(fused[2]["score"], 1 / 62)

    def test_scores_do_not_affect_fusion(self):
        a = [result("musk.txt", 1, 0.9), result("sam.txt", 1, 0.1)]
        b = [result("musk.txt", 1, 1000), result("sam.txt", 1, 500)]
        self.assertEqual(rrf([a]), rrf([b]))

    def test_deduplication_uses_filename_and_paragraph(self):
        a = result("musk.txt", 1, 0.9)
        b = result("sam.txt", 1, 5.0)
        fused = rrf([[a], [b]])
        self.assertEqual(len(fused), 2)
        self.assertEqual([r["payload"]["filePath"] for r in fused], ["musk.txt", "sam.txt"])

    def test_duplicate_within_one_list_counts_once(self):
        a = result("musk.txt", 1, 0.9)
        fused = rrf([[a, a], [a]])
        self.assertEqual(len(fused), 1)
        self.assertAlmostEqual(fused[0]["score"], 2 / 61)

    def test_limit_and_empty_results(self):
        a = result("musk.txt", 1, 0.9)
        b = result("sam.txt", 1, 5.0)
        self.assertEqual(len(rrf([[a], [b]], limit=1)), 1)
        self.assertEqual(rrf([[a]], limit=0), [])
        self.assertEqual(rrf([[], []]), [])
        self.assertEqual(rrf([]), [])
        self.assertEqual(rrf([[], [a]]), rrf([[a]]))

    def test_does_not_modify_input(self):
        original = result("musk.txt", 1, 0.9)
        fused = rrf([[original]])
        self.assertEqual(original["score"], 0.9)
        fused[0]["payload"]["text"] = "Edited output"
        self.assertNotEqual(original["payload"]["text"], "Edited output")


def run_live_test():
    from app.shared.create_embedding import create_embedding
    from app.querying.retrieval.retrieve_chunks import retrieve_chunks
    from app.querying.retrieval.retrieve_bm25 import retrieve_bm25

    query = "Who founded SpaceX?"
    embedding = create_embedding([query], purpose="query")[0]
    dense = retrieve_chunks(embedding)
    sparse = retrieve_bm25(query)
    fused = rrf([dense, sparse])

    assert fused, "No fused results found"
    assert len(fused) <= 3
    assert len({(r["payload"]["filePath"], r["payload"]["paragraphIndex"]) for r in fused}) == len(fused)
    assert all(a["score"] >= b["score"] for a, b in zip(fused, fused[1:]))

    for label, results in [("Dense", dense), ("BM25", sparse), ("RRF", fused)]:
        print(f"\n{label} results:")
        for rank, item in enumerate(results, start=1):
            payload = item["payload"]
            print(f"{rank}. {payload['filePath']} | Para {payload['paragraphIndex']} | Score: {item['score']:.6f}")

    print("\nHybrid retrieval test passed.")


if __name__ == "__main__":
    if "--live" in sys.argv:
        run_live_test()
    else:
        unittest.main(verbosity=2)
