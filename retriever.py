"""
retriever.py — takes a natural-language query, embeds it with the SAME
model used in embedder.py (critical — mismatched embedding models produce
meaningless similarity scores), and searches Qdrant for the closest chunks.
Returns results with full metadata so each hit is a real, citable location
in the codebase (file + line numbers), not just floating text.
"""

from pathlib import Path
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

MODEL_NAME = "all-MiniLM-L6-v2"  # must match embedder.py exactly

SRC_DIR = Path(__file__).parent
PROJECT_ROOT = SRC_DIR.parent
QDRANT_DIR = PROJECT_ROOT / "qdrant_db"
COLLECTION_NAME = "codesense_chunks"

# module-level so the model loads once, not on every call to retrieve()
_model = None
_client = None


def _get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def _get_client():
    global _client
    if _client is None:
        _client = QdrantClient(path=str(QDRANT_DIR))
    return _client


def retrieve(query: str, top_k: int = 5):
    """
    Embed `query` and return the top_k most similar chunks from Qdrant.
    Each result is a dict with the chunk's metadata plus a similarity `score`.
    """
    model = _get_model()
    client = _get_client()

    query_vector = model.encode(query).tolist()

    hits = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
    ).points

    results = []
    for h in hits:
        result = dict(h.payload)
        result["score"] = h.score
        results.append(result)
    return results


def format_result(result: dict) -> str:
    """Human-readable citation-style formatting for one retrieved chunk."""
    location = f"{result['path']}:{result['start_line']}-{result['end_line']}"
    return (
        f"[{result['score']:.3f}] {result['qualified_name']}  ({location})\n"
        f"{result['text'][:200]}{'...' if len(result['text']) > 200 else ''}"
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python retriever.py \"your query here\"")
        sys.exit(1)

    query = " ".join(sys.argv[1:])
    results = retrieve(query, top_k=5)

    print(f"query: {query}\n")
    for r in results:
        print(format_result(r))
        print()