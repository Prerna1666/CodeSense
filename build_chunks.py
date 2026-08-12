"""
build_chunks.py — the entrypoint script. Wires ingest.py + chunker.py together
and writes every chunk from a codebase into data/chunks.jsonl, one JSON object
per line. Run this once per codebase snapshot; downstream steps (embedding,
ChromaDB) read from the resulting file instead of re-parsing source.
"""

import json
from pathlib import Path

from ingest import load_python_files
from chunker import chunk_file

# Anchor paths to this script's location, not the current working directory,
# so `python build_chunks.py` works no matter where you run it from.
SRC_DIR = Path(__file__).parent
PROJECT_ROOT = SRC_DIR.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "chunks.jsonl"


def build_chunks(source_root: Path, output_path: Path = DEFAULT_OUTPUT):
    """
    Walk `source_root` for .py files, chunk each one, and write every
    resulting chunk as one line of JSON to `output_path`.
    Returns (total_files, total_chunks) for a quick summary.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_files = 0
    total_chunks = 0

    with open(output_path, "w", encoding="utf-8") as out_file:
        for file_data in load_python_files(source_root):
            total_files += 1
            chunks = chunk_file(file_data["path"], file_data["content"])
            for chunk in chunks:
                out_file.write(json.dumps(chunk) + "\n")
                total_chunks += 1

    return total_files, total_chunks


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python build_chunks.py <path-to-codebase>")
        print("Example: python build_chunks.py /path/to/some/repo")
        sys.exit(1)

    source_root = Path(sys.argv[1])
    if not source_root.exists():
        print(f"Path does not exist: {source_root}")
        sys.exit(1)

    total_files, total_chunks = build_chunks(source_root)

    print(f"processed {total_files} files")
    print(f"wrote {total_chunks} chunks to {DEFAULT_OUTPUT}")