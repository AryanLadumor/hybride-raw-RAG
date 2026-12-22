import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

from app.config import settings
from app.querying.build_context import build_context
from app.querying.generate_response import (
    INSUFFICIENT_EVIDENCE,
    SYSTEM_INSTRUCTION,
    check_model,
    generate_response,
)
from app.querying.query import run_query
from app.querying.retrieval.retrieve_bm25 import retrieve_bm25


def mock_gemini_client(text: str):
    manager = MagicMock()
    client = manager.__enter__.return_value
    client.models.generate_content.return_value = SimpleNamespace(text=text)
    return manager, client


class QueryTests(unittest.TestCase):
    def test_context_format(self):
        chunks = [
            {"payload": {"filePath": "musk.txt", "paragraphIndex": 3, "text": "First passage"}, "score": 0.03},
            {"payload": {"filePath": "sam.txt", "paragraphIndex": 1, "text": "Second passage"}, "score": 0.02},
        ]
        self.assertEqual(
            build_context(chunks),
            "File: musk.txt | Para 3\nFirst passage\n\nFile: sam.txt | Para 1\nSecond passage",
        )
        self.assertEqual(build_context([]), "")

    def test_gemini_request(self):
        manager, client = mock_gemini_client("Answer [musk.txt, Para 3]")
        with patch("app.querying.generate_response._create_client", return_value=manager):
            answer = generate_response("Question?", "File: musk.txt | Para 3\nPassage")

        self.assertEqual(answer, "Answer [musk.txt, Para 3]")
        client.models.generate_content.assert_called_once_with(
            model=settings.gemini_model,
            contents="Question: Question?\n\nReference passages:\nFile: musk.txt | Para 3\nPassage",
            config={"system_instruction": SYSTEM_INSTRUCTION},
        )
        manager.__exit__.assert_called_once()

    def test_empty_context_skips_gemini(self):
        with patch("app.querying.generate_response._create_client") as factory:
            self.assertEqual(generate_response("Question?", ""), INSUFFICIENT_EVIDENCE)
            factory.assert_not_called()

    def test_empty_gemini_response(self):
        manager, _ = mock_gemini_client(" ")
        with patch("app.querying.generate_response._create_client", return_value=manager):
            with self.assertRaises(RuntimeError):
                generate_response("Question?", "Passage")

    def test_model_check(self):
        manager, client = mock_gemini_client("unused")
        client.models.get.return_value = SimpleNamespace(
            name=f"models/{settings.gemini_model}", supported_actions=["generateContent"]
        )
        with patch("app.querying.generate_response._create_client", return_value=manager):
            self.assertEqual(check_model(), f"models/{settings.gemini_model}")
            client.models.get.assert_called_once_with(model=settings.gemini_model)
            client.models.get.return_value.supported_actions = ["embedContent"]
            with self.assertRaises(RuntimeError):
                check_model()

    def test_query_pipeline(self):
        question = "Who founded SpaceX?"
        sparse = retrieve_bm25(question)
        # Mock external services; use real BM25, RRF and context construction.
        dense_module = ModuleType("app.querying.retrieval.retrieve_chunks")
        dense_module.retrieve_chunks = MagicMock(return_value=list(reversed(sparse)))
        manager, client = mock_gemini_client("Mock answer [musk.txt, Para 3]")

        with patch.dict(sys.modules, {dense_module.__name__: dense_module}), \
             patch("app.querying.query.create_embedding", return_value=[[0.0] * 768]) as embed, \
             patch("app.querying.generate_response._create_client", return_value=manager):
            output = run_query(question, scope="samples")

        embed.assert_called_once_with([question], purpose="query")
        dense_module.retrieve_chunks.assert_called_once_with([0.0] * 768)
        self.assertEqual(output["answer"], "Mock answer [musk.txt, Para 3]")
        self.assertEqual(len(output["sources"]), 3)
        self.assertEqual(
            client.models.generate_content.call_args.kwargs["contents"],
            f"Question: {question}\n\nReference passages:\n{build_context(output['sources'])}",
        )

    def test_empty_question(self):
        with self.assertRaises(ValueError):
            run_query("   ")


if __name__ == "__main__":
    unittest.main(verbosity=2)
