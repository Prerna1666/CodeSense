"""
store.py — joins chunks.jsonl + embeddings.jsonl on chunk_id, and loads
everything into a persistent Qdrant collection on disk (local embedded mode,
no server/Docker required). Run once after embedder.py. Safe to re-run — it
wipes and rebuilds the collection each time, so it never silently duplicates.

Note: Qdrant point IDs must be unsigned integers or UUIDs (not arbitrary
strings), so we use an incrementing integer as the point ID and keep the
real chunk_id inside the payload for lookups/filtering.
"""

import json
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

SRC_DIR = Path(__file__).parent
PROJECT_ROOT = SRC_DIR.parent
CHUNKS_PATH = PROJECT_ROOT / "data" / "chunks.jsonl"
EMBEDDINGS_PATH = PROJECT_ROOT / "data" / "embeddings.jsonl"
QDRANT_DIR = PROJECT_ROOT / "qdrant_db"
COLLECTION_NAME = "codesense_chunks"
VECTOR_SIZE = 384  # matches all-MiniLM-L6-v2's output dimension


def load_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def build_payload(chunk: dict) -> dict:
    """Everything we want retrievable/filterable at query time, alongside the vector."""
    return {
        "chunk_id": chunk["chunk_id"],
        "path": chunk["path"],
        "start_line": chunk["start_line"],
        "end_line": chunk["end_line"],
        "node_type": chunk["node_type"],
        "name": chunk["name"],
        "parent_class": chunk["parent_class"],
        "qualified_name": chunk["qualified_name"],
        "docstring": chunk["docstring"],
        "text": chunk["text"],
    }


def build_store():
    """
    Join chunks + embeddings on chunk_id, load into a fresh Qdrant collection
    persisted to disk. Returns the number of chunks stored.
    """
    chunks_by_id = {c["chunk_id"]: c for c in load_jsonl(CHUNKS_PATH)}
    embeddings_by_id = {e["chunk_id"]: e["embedding"] for e in load_jsonl(EMBEDDINGS_PATH)}

    missing = set(chunks_by_id) - set(embeddings_by_id)
    if missing:
        print(f"warning: {len(missing)} chunks have no matching embedding, skipping them")

    client = QdrantClient(path=str(QDRANT_DIR))

    # delete-if-exists so re-running this script doesn't duplicate entries
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )

    points = []
    for i, (chunk_id, chunk) in enumerate(chunks_by_id.items()):
        if chunk_id not in embeddings_by_id:
            continue
        points.append(PointStruct(
            id=i,  # integer id required by Qdrant; real chunk_id lives in payload
            vector=embeddings_by_id[chunk_id],
            payload=build_payload(chunk),
        ))

    # upsert in batches to avoid overly large single requests on big codebases
    batch_size = 100
    for i in range(0, len(points), batch_size):
        client.upsert(collection_name=COLLECTION_NAME, points=points[i:i + batch_size])

    return len(points)


if __name__ == "__main__":
    count = build_store()
    print(f"stored {count} chunks in Qdrant at {QDRANT_DIR}")