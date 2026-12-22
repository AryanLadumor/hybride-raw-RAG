import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from app.main import app
from app.config import settings
from app.routers.query import demo_requests
from app.querying.generate_response import INSUFFICIENT_EVIDENCE


class QueryAPITests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_query_success(self):
        result = {
            "answer": "Example answer [musk.txt, Para 3]",
            "sources": [{
                "payload": {"text": "Example passage", "filePath": "musk.txt", "paragraphIndex": 3},
                "score": 0.032,
            }],
        }
        with patch("app.routers.query.run_query", return_value=result) as query:
            response = self.client.post("/query", json={"question": "  Who founded SpaceX?  "})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), result)
        query.assert_called_once_with("Who founded SpaceX?")

    def test_invalid_requests(self):
        invalid = [{}, {"question": ""}, {"question": "   "}, {"question": None},
                   {"question": 123}, {"question": "a" * 2001},
                   {"question": "Valid?", "unknown": True}]
        with patch("app.routers.query.run_query") as query:
            for body in invalid:
                with self.subTest(body=body):
                    self.assertEqual(self.client.post("/query", json=body).status_code, 422)
            query.assert_not_called()

    def test_empty_sources(self):
        result = {"answer": INSUFFICIENT_EVIDENCE, "sources": []}
        with patch("app.routers.query.run_query", return_value=result):
            response = self.client.post("/query", json={"question": "Unknown fact?"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), result)

    def test_internal_error_is_sanitized(self):
        with patch("app.routers.query.run_query", side_effect=RuntimeError("private provider details")), \
             self.assertLogs("app.routers.query", level="ERROR") as logs:
            response = self.client.post("/query", json={"question": "Question?"})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {"detail": "Unable to complete the query."})
        self.assertNotIn("private provider details", " ".join(logs.output))

    def test_upstream_errors(self):
        for error, expected_status in [(httpx.ConnectError("private provider details"), 502),
                                       (httpx.ReadTimeout("private request"), 504)]:
            with self.subTest(error=type(error).__name__), \
                 patch("app.routers.query.run_query", side_effect=error), \
                 self.assertLogs("app.routers.query", level="WARNING"):
                response = self.client.post("/query", json={"question": "Question?"})
                self.assertEqual(response.status_code, expected_status)
                self.assertNotIn("private", response.text)

    def test_existing_endpoints_and_openapi(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/health").json()["status"], "ok")
        schema = self.client.get("/openapi.json").json()
        self.assertIn("post", schema["paths"]["/query"])
        self.assertIn("QueryRequest", schema["components"]["schemas"])
        self.assertIn("QueryResponse", schema["components"]["schemas"])

    def test_demo_frontend(self):
        response = self.client.get("/demo")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertIn("Hybrid RAG", response.text)
        with patch.object(settings, "public_demo", True):
            self.assertIn("text/html", self.client.get("/").headers["content-type"])

    def test_public_demo_rate_limit(self):
        demo_requests.clear()
        self.addCleanup(demo_requests.clear)
        result = {"answer": "Example", "sources": []}
        with patch.object(settings, "public_demo", True), patch("app.routers.query.run_query", return_value=result) as query:
            for _ in range(5):
                self.assertEqual(self.client.post("/query", json={"question": "Test"}).status_code, 200)
            self.assertEqual(self.client.post("/query", json={"question": "Test"}).status_code, 429)
            self.assertEqual(query.call_count, 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
