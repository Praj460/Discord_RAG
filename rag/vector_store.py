import json
import sqlite3
import math
from config import DB_PATH, TOP_K


def _cosine_sim(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class VectorStore:
    """Simple SQLite-backed vector store with cosine similarity search."""

    def __init__(self):
        self.conn = sqlite3.connect(str(DB_PATH))
        self._init_tables()

    def _init_tables(self):
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS chunks ("
            "  id INTEGER PRIMARY KEY AUTOINCREMENT,"
            "  text TEXT NOT NULL,"
            "  source TEXT NOT NULL,"
            "  chunk_id INTEGER NOT NULL,"
            "  embedding TEXT NOT NULL"
            ")"
        )
        self.conn.commit()

    def is_empty(self) -> bool:
        row = self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        return row[0] == 0

    def add(self, chunks: list[dict], embeddings: list[list[float]]):
        """Insert chunks and their embeddings."""
        for chunk, emb in zip(chunks, embeddings):
            self.conn.execute(
                "INSERT INTO chunks (text, source, chunk_id, embedding) VALUES (?, ?, ?, ?)",
                (chunk["text"], chunk["source"], chunk["chunk_id"], json.dumps(emb)),
            )
        self.conn.commit()

    def search(self, query_vec: list[float], top_k: int = TOP_K) -> list[dict]:
        """Return top-k most similar chunks via cosine similarity."""
        rows = self.conn.execute(
            "SELECT id, text, source, embedding FROM chunks"
        ).fetchall()

        scored = []
        for row_id, text, source, emb_json in rows:
            emb = json.loads(emb_json)
            sim = _cosine_sim(query_vec, emb)
            scored.append({"text": text, "source": source, "score": sim})

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def clear(self):
        self.conn.execute("DELETE FROM chunks")
        self.conn.commit()

    def close(self):
        self.conn.close()