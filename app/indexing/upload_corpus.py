"""Persistent local document metadata and an inverted index for custom BM25."""

import math
import sqlite3
from collections import Counter, defaultdict
from contextlib import contextmanager
from heapq import nlargest
from pathlib import Path
from uuid import uuid4

from app.config import settings
from app.querying.tokenisation import tokenize_for_bm25


class UploadedCorpus:
    def __init__(self, path: Path | None = None):
        self.path = path or settings.upload_database

    @contextmanager
    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY, value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    byte_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    token_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    ordinal INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    length INTEGER NOT NULL,
                    UNIQUE(document_id, ordinal)
                );
                CREATE TABLE IF NOT EXISTS postings (
                    term TEXT NOT NULL,
                    chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
                    frequency INTEGER NOT NULL,
                    PRIMARY KEY(term, chunk_id)
                );
            """)
            yield connection
        finally:
            connection.close()

    def collection_name(self) -> str:
        # A local workspace gets its own vector collection. Another installation
        # using the same Qdrant account cannot mix its uploaded documents with it.
        with self.connect() as db:
            with db:
                db.execute("INSERT OR IGNORE INTO metadata VALUES ('workspace', ?)", (uuid4().hex,))
                workspace = db.execute("SELECT value FROM metadata WHERE key = 'workspace'").fetchone()[0]
        return f"{settings.embedding_collection}_uploads_{workspace}"

    def contains_filename(self, name: str) -> bool:
        with self.connect() as db:
            return db.execute("SELECT 1 FROM documents WHERE name = ?", (name,)).fetchone() is not None

    def has_documents(self) -> bool:
        with self.connect() as db:
            return db.execute("SELECT 1 FROM documents LIMIT 1").fetchone() is not None

    def list_documents(self, offset: int = 0, limit: int = 50) -> dict:
        with self.connect() as db:
            totals = db.execute("SELECT COUNT(*), COALESCE(SUM(chunk_count), 0) FROM documents").fetchone()
            rows = db.execute("""
                SELECT name, byte_count, chunk_count, created_at FROM documents
                ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?
            """, (limit, offset)).fetchall()
            return {"documents": [dict(row) for row in rows], "total": totals[0], "chunks": totals[1]}

    def add_document(self, document_id: str, name: str, byte_count: int, chunks: list[str]):
        """Publish all chunks and their term frequencies in one SQLite transaction."""
        with self.connect() as db:
            with db:
                db.execute("INSERT INTO documents (id, name, byte_count, chunk_count, token_count) VALUES (?, ?, ?, ?, 0)",
                           (document_id, name, byte_count, len(chunks)))
                total_tokens = 0
                for ordinal, text in enumerate(chunks, start=1):
                    tokens = tokenize_for_bm25(text)
                    counts = Counter(tokens)
                    total_tokens += len(tokens)
                    cursor = db.execute("INSERT INTO chunks (document_id, ordinal, text, length) VALUES (?, ?, ?, ?)",
                                        (document_id, ordinal, text, len(tokens)))
                    db.executemany("INSERT INTO postings VALUES (?, ?, ?)",
                                   ((term, cursor.lastrowid, count) for term, count in counts.items()))
                db.execute("UPDATE documents SET token_count = ? WHERE id = ?", (total_tokens, document_id))

    def chunk_payload(self, document_id: str, ordinal: int) -> dict | None:
        """Only committed local chunks are visible to the query pipeline."""
        with self.connect() as db:
            row = db.execute("""
                SELECT d.name, c.ordinal, c.text FROM chunks c JOIN documents d ON d.id = c.document_id
                WHERE c.document_id = ? AND c.ordinal = ?
            """, (document_id, ordinal)).fetchone()
        if row is None:
            return None
        return {"filePath": row["name"], "paragraphIndex": row["ordinal"], "text": row["text"]}

    def retrieve_bm25(self, query: str, limit: int = 3) -> list[dict]:
        terms = list(dict.fromkeys(tokenize_for_bm25(query)))
        if not terms or limit <= 0:
            return []

        with self.connect() as db:
            # A single read transaction keeps corpus statistics and postings consistent.
            db.execute("BEGIN")
            n, total_tokens = db.execute("SELECT COALESCE(SUM(chunk_count),0), COALESCE(SUM(token_count),0) FROM documents").fetchone()
            if not n or not total_tokens:
                return []
            avgdl = total_tokens / n
            marks = ",".join("?" for _ in terms)
            dfs = db.execute(f"SELECT term, COUNT(*) FROM postings WHERE term IN ({marks}) GROUP BY term", terms)
            idfs = {term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in dfs}

            scores = defaultdict(float)
            rows = db.execute(f"""
                SELECT p.term, p.chunk_id, p.frequency, c.length
                FROM postings p JOIN chunks c ON c.id = p.chunk_id
                WHERE p.term IN ({marks})
            """, terms)
            k1, b = 1.2, 0.75
            for term, chunk_id, tf, dl in rows:
                norm = 1 - b + b * dl / avgdl
                scores[chunk_id] += idfs[term] * (tf * (k1 + 1)) / (tf + k1 * norm)

            top = nlargest(limit, scores, key=lambda chunk_id: (scores[chunk_id], -chunk_id))
            results = []
            for chunk_id in top:
                row = db.execute("""
                    SELECT d.name, c.ordinal, c.text FROM chunks c JOIN documents d ON d.id = c.document_id
                    WHERE c.id = ?
                """, (chunk_id,)).fetchone()
                results.append({"payload": {"filePath": row["name"], "paragraphIndex": row["ordinal"], "text": row["text"]},
                                "score": scores[chunk_id]})
            return results
