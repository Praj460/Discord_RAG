from pathlib import Path
from config import CHUNK_SIZE, CHUNK_OVERLAP


def load_and_chunk(file_path: Path) -> list[dict]:
    """Load a text/markdown file and split it into overlapping chunks.

    Returns a list of dicts: {"text": str, "source": str, "chunk_id": int}
    """
    text = file_path.read_text(encoding="utf-8")
    source = file_path.name
    chunks = []
    start = 0
    idx = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append({"text": chunk_text, "source": source, "chunk_id": idx})
            idx += 1
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def load_all_documents(knowledge_dir: Path) -> list[dict]:
    """Load and chunk all .md and .txt files from the knowledge directory."""
    all_chunks = []
    for ext in ("*.md", "*.txt"):
        for f in sorted(knowledge_dir.glob(ext)):
            all_chunks.extend(load_and_chunk(f))
    return all_chunks