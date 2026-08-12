"""
embedder.py — turns chunk text into vectors using sentence-transformers.
Reads chunks.jsonl, writes embeddings.jsonl (chunk_id + vector pairs).
Kept separate from store.py: this file only knows about text -> vector,
not about ChromaDB or any specific vector database.
"""

import json
from pathlib import Path
from sentence_transformers import SentenceTransformer

# all-MiniLM-L6-v2: small (80MB), fast, runs on CPU, no API key needed.
# 384-dim vectors — good default for code/text semantic search at this scale.
MODEL_NAME = "all-MiniLM-L6-v2"

SRC_DIR = Path(__file__).parent
PROJECT_ROOT = SRC_DIR.parent
DEFAULT_CHUNKS_PATH = PROJECT_ROOT / "data" / "chunks.jsonl"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "embeddings.jsonl"


def load_chunks(chunks_path: Path):
    """Generator: yields one chunk dict at a time from chunks.jsonl."""
    with open(chunks_path, "r", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def embed_chunks(chunks_path: Path = DEFAULT_CHUNKS_PATH,
                  output_path: Path = DEFAULT_OUTPUT_PATH,
                  batch_size: int = 32):
    """
    Read every chunk, embed its text in batches (much faster than one at a
    time), and write chunk_id + vector pairs to output_path.
    Returns the number of chunks embedded.
    """
    model = SentenceTransformer(MODEL_NAME)

    chunks = list(load_chunks(chunks_path))  # small enough (~500) to hold in memory
    texts = [c["text"] for c in chunks]

    # batching lets the model process many chunks at once on CPU/GPU,
    # much faster than calling model.encode() once per chunk in a loop
    vectors = model.encode(texts, batch_size=batch_size, show_progress_bar=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as out_file:
        for chunk, vector in zip(chunks, vectors):
            record = {
                "chunk_id": chunk["chunk_id"],
                "embedding": vector.tolist(),  # numpy array -> plain list for JSON
            }
            out_file.write(json.dumps(record) + "\n")

    return len(chunks)


if __name__ == "__main__":
    count = embed_chunks()
    print(f"embedded {count} chunks -> {DEFAULT_OUTPUT_PATH}")