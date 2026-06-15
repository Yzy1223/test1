from __future__ import annotations

import argparse
import json
import sqlite3
from hashlib import sha256
from pathlib import Path
from typing import Iterable

from serve.config import get_settings
from serve.embedding_models import build_embedding_model


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 120) -> Iterable[str]:
    """Split cleaned text into overlapping chunks for retrieval."""
    text = " ".join(text.split())
    if not text:
        return
    start = 0
    while start < len(text):
        yield text[start : start + chunk_size]
        start += max(1, chunk_size - overlap)


def init_db(conn: sqlite3.Connection) -> None:
    """Create document and chunk tables needed by the local RAG store."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS documents (
            document_id TEXT PRIMARY KEY,
            title TEXT,
            url TEXT,
            source TEXT,
            published_at TEXT,
            body TEXT NOT NULL,
            metadata_json TEXT NOT NULL DEFAULT '{}'
        );

        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            title TEXT,
            url TEXT,
            source TEXT,
            published_at TEXT,
            text TEXT NOT NULL,
            vector_json TEXT NOT NULL,
            FOREIGN KEY(document_id) REFERENCES documents(document_id)
        );

        CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
        CREATE INDEX IF NOT EXISTS idx_chunks_published_at ON chunks(published_at);
        """
    )


def stable_id(*parts: str) -> str:
    """Generate a stable short SHA-256 identifier from text parts."""
    return sha256("\n".join(parts).encode("utf-8")).hexdigest()[:32]


def ingest(input_path: Path, db_path: Path) -> int:
    """Load JSONL documents, chunk them, embed them, and write them into SQLite."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    embedding_model = build_embedding_model(get_settings())
    with sqlite3.connect(db_path) as conn:
        init_db(conn)
        with input_path.open("r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                item = json.loads(line)
                body = item.get("body") or item.get("text") or ""
                url = item.get("url") or ""
                title = item.get("title") or ""
                document_id = item.get("document_id") or stable_id(url, title, body[:200])
                metadata = item.get("metadata") or {}

                conn.execute(
                    """
                    INSERT OR REPLACE INTO documents
                    (document_id, title, url, source, published_at, body, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        document_id,
                        title,
                        url,
                        item.get("source"),
                        item.get("published_at"),
                        body,
                        json.dumps(metadata, ensure_ascii=False),
                    ),
                )
                conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))

                chunks = list(chunk_text(body))
                embedding_texts = [
                    "\n".join(part for part in (title, item.get("source") or "", chunk) if part) for chunk in chunks
                ]
                vectors = embedding_model.embed_documents(embedding_texts) if embedding_texts else []

                for chunk_index, chunk in enumerate(chunks):
                    chunk_id = stable_id(document_id, str(chunk_index), chunk)
                    conn.execute(
                        """
                        INSERT INTO chunks
                        (chunk_id, document_id, chunk_index, title, url, source, published_at, text, vector_json)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            chunk_id,
                            document_id,
                            chunk_index,
                            title,
                            url,
                            item.get("source"),
                            item.get("published_at"),
                            chunk,
                            json.dumps(vectors[chunk_index]),
                        ),
                    )
                count += 1
    return count


def main() -> None:
    """Parse CLI arguments and ingest a JSONL file into the RAG database."""
    parser = argparse.ArgumentParser(description="Ingest JSONL documents into the local RAG store.")
    parser.add_argument("input", type=Path)
    parser.add_argument("--db", type=Path, default=Path("data/rag.sqlite3"))
    args = parser.parse_args()
    total = ingest(args.input, args.db)
    print(f"Ingested {total} documents into {args.db}")


if __name__ == "__main__":
    main()
