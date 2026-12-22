import math
import unittest
from pathlib import Path
from unittest.mock import patch

from app.querying.retrieval.retrieve_bm25 import retrieve_bm25
from app.querying.tokenisation import tokenize_for_bm25


class BM25Tests(unittest.TestCase):
    def test_tokenization(self):
        self.assertEqual(
            tokenize_for_bm25("The café's rockets, founded in 2002!"),
            ["cafe", "s", "rocket", "found", "2002"],
        )
        self.assertEqual(
            tokenize_for_bm25("The rockets", remove_stopwords=False, stem=False),
            ["the", "rockets"],
        )
        self.assertEqual(tokenize_for_bm25(""), [])
        self.assertEqual(tokenize_for_bm25("αβγ_Ⅷ"), ["αβγ", "ⅷ"])

    def test_formula_on_small_corpus(self):
        # Two paragraphs: lengths 3 and 1, only the first contains 'rocket'.
        with patch("app.querying.retrieval.retrieve_bm25.DOCUMENT_PATHS", [Path("sample.txt")]), \
             patch("app.querying.retrieval.retrieve_bm25.load_document", return_value="rocket rocket space\n\nmoon"):
            results = retrieve_bm25("rocket rocket")
            self.assertEqual(len(results), 1)
            expected_idf = math.log(2)
            expected_score = expected_idf * (2 * 2.2) / (2 + 1.2 * (0.25 + 0.75 * 3 / 2))
            self.assertAlmostEqual(results[0]["score"], expected_score)
            self.assertEqual(results[0]["payload"]["filePath"], "sample.txt")
            self.assertEqual(results[0]["payload"]["paragraphIndex"], 1)

    def test_real_corpus(self):
        results = retrieve_bm25("Who founded SpaceX?")
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0]["payload"]["filePath"], "musk.txt")
        self.assertTrue(all(result["score"] > 0 for result in results))
        self.assertEqual(
            [result["score"] for result in results],
            sorted((result["score"] for result in results), reverse=True),
        )
        for result in results:
            self.assertEqual(set(result), {"payload", "score"})
            self.assertEqual(set(result["payload"]), {"text", "filePath", "paragraphIndex"})
            self.assertGreaterEqual(result["payload"]["paragraphIndex"], 1)

    def test_duplicate_query_terms(self):
        self.assertEqual(retrieve_bm25("SpaceX"), retrieve_bm25("SpaceX SpaceX"))

    def test_no_matches(self):
        self.assertEqual(retrieve_bm25("zzzznonexistentterm"), [])
        self.assertEqual(retrieve_bm25("the and of"), [])
        self.assertEqual(retrieve_bm25(""), [])
        self.assertEqual(retrieve_bm25("SpaceX", limit=0), [])

    def test_empty_corpus(self):
        with patch("app.querying.retrieval.retrieve_bm25.DOCUMENT_PATHS", []):
            self.assertEqual(retrieve_bm25("rocket"), [])
        with patch("app.querying.retrieval.retrieve_bm25.DOCUMENT_PATHS", [Path("sample.txt")]), \
             patch("app.querying.retrieval.retrieve_bm25.load_document", return_value="the and of"):
            self.assertEqual(retrieve_bm25("rocket"), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
