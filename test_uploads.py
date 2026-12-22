import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from uuid import uuid4

from app.config import settings
from app.indexing.upload_corpus import UploadedCorpus
from app.indexing.upload_document import (
    MAX_CHUNK_CHARS, UploadValidationError, index_upload, split_uploaded_text, validate_upload,
)
from app.main import app
from app.querying.query import run_query
from app.querying.retrieval.retrieve_uploaded_chunks import retrieve_uploaded_chunks


def fake_embedding(texts, purpose="document"):
    return [([1.0, 0.0] if "rocket" in text.lower() else [0.0, 1.0]) + [0.0] * 766 for text in texts]


class UploadTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "corpus.sqlite3"
        self.corpus = UploadedCorpus(self.path)
        self.vector_db = QdrantClient(":memory:")
        self.addCleanup(self.vector_db.close)
        self.module = ModuleType("app.shared.qdrant_client")
        self.module.client = self.vector_db
        for patcher in [
            patch.dict(sys.modules, {self.module.__name__: self.module}),
            patch.object(settings, "upload_database", self.path),
            patch("app.indexing.upload_document.create_embedding", side_effect=fake_embedding),
            patch("app.querying.query.create_embedding", side_effect=fake_embedding),
        ]:
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_uploads_are_persistent_and_searchable(self):
        index_upload("space.txt", b"rocket rocket space\n\nmoon", self.corpus)
        index_upload("garden.txt", b"flowers grow", self.corpus)
        reopened = UploadedCorpus(self.path)
        self.assertEqual(reopened.collection_name(), self.corpus.collection_name())
        self.assertEqual(reopened.list_documents()["total"], 2)
        self.assertEqual(reopened.list_documents()["chunks"], 3)
        bm25 = reopened.retrieve_bm25("rocket rocket")
        self.assertEqual(bm25, reopened.retrieve_bm25("rocket"))
        self.assertEqual(bm25[0]["payload"]["filePath"], "space.txt")
        dense = retrieve_uploaded_chunks(fake_embedding(["rocket"])[0], reopened)
        self.assertEqual(dense[0]["payload"], bm25[0]["payload"])

    def test_bm25_matches_formula(self):
        import math
        index_upload("two.txt", b"rocket rocket space\n\nmoon", self.corpus)
        result = self.corpus.retrieve_bm25("rocket")[0]
        expected = math.log(2) * (2 * 2.2) / (2 + 1.2 * (0.25 + 0.75 * 3 / 2))
        self.assertAlmostEqual(result["score"], expected)

    def test_duplicates_do_not_overwrite(self):
        index_upload("same.txt", b"rocket", self.corpus)
        with self.assertRaises(UploadValidationError):
            index_upload("SAME.txt", b"flowers", self.corpus)
        self.assertEqual(self.corpus.list_documents()["total"], 1)
        self.assertEqual(self.corpus.retrieve_bm25("flowers"), [])

    def test_validation_and_chunk_size(self):
        for filename, content in [("bad.pdf", b"text"), ("../bad.txt", b"text"),
                                  ("empty.txt", b"  "), ("binary.txt", b"\0\xff")]:
            with self.subTest(filename=filename), self.assertRaises(UploadValidationError):
                validate_upload(filename, content)
        with self.assertRaises(UploadValidationError):
            validate_upload("large.txt", b"a" * (10 * 1024 * 1024 + 1))
        self.assertEqual(validate_upload("utf16.txt", "hello".encode("utf-16")), ["hello"])
        chunks = split_uploaded_text("word " * 2000)
        self.assertTrue(all(0 < len(chunk) <= MAX_CHUNK_CHARS for chunk in chunks))
        self.assertEqual(" ".join(chunks).split(), ("word " * 2000).split())

    def test_batches_and_rollback(self):
        raw = "\n\n".join(f"rocket {i}" for i in range(17)).encode()
        with patch("app.indexing.upload_document.create_embedding", side_effect=[fake_embedding(["rocket"] * 16), RuntimeError("failure")]):
            with self.assertRaises(RuntimeError):
                index_upload("rollback.txt", raw, self.corpus)
        self.assertFalse(self.corpus.has_documents())
        self.assertEqual(self.vector_db.count(collection_name=self.corpus.collection_name()).count, 0)
        index_upload("rollback.txt", raw, self.corpus)
        self.assertEqual(self.corpus.list_documents()["chunks"], 17)

    def test_orphan_points_are_not_returned(self):
        index_upload("real.txt", b"rocket", self.corpus)
        self.vector_db.upsert(collection_name=self.corpus.collection_name(), points=[PointStruct(
            id=str(uuid4()), vector=fake_embedding(["rocket"])[0],
            payload={"uploadId": "missing", "filePath": "orphan.txt", "paragraphIndex": 1, "text": "orphan"},
        )])
        results = retrieve_uploaded_chunks(fake_embedding(["rocket"])[0], self.corpus)
        self.assertEqual([r["payload"]["filePath"] for r in results], ["real.txt"])

    def test_empty_workspace_does_not_call_embedding_or_gemini(self):
        with patch("app.querying.query.create_embedding") as embed, patch("app.querying.query.generate_response") as generate:
            self.assertEqual(run_query("rocket")["sources"], [])
            embed.assert_not_called()
            generate.assert_not_called()

    def test_upload_and_query_through_api(self):
        with TestClient(app) as client:
            response = client.post("/documents", files=[("files", ("space.txt", b"rocket launched", "text/plain")),
                                                        ("files", ("garden.txt", b"flowers grow", "text/plain")),
                                                        ("files", ("bad.pdf", b"bad", "application/pdf"))])
            self.assertEqual(response.status_code, 200)
            self.assertEqual(len(response.json()["indexed"]), 2)
            self.assertEqual(len(response.json()["failed"]), 1)
            self.assertEqual(client.get("/documents?limit=1").json()["total"], 2)
            self.assertEqual(len(client.get("/documents?limit=1").json()["documents"]), 1)
            self.assertIn("Choose TXT files", client.get("/").text)
            manager = MagicMock()
            gemini = manager.__enter__.return_value
            gemini.models.generate_content.return_value = SimpleNamespace(text="Rocket launched [space.txt, Para 1]")
            with patch("app.querying.generate_response._create_client", return_value=manager):
                response = client.post("/query", json={"question": "rocket"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["sources"][0]["payload"]["filePath"], "space.txt")
            self.assertIn("rocket launched", gemini.models.generate_content.call_args.kwargs["contents"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
