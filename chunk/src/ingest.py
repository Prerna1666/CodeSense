from pathlib import Path

SKIP_DIRS = {"tests", ".git", "docs", "__pycache__"}


def load_python_files(root: Path):
    
    for path in root.rglob("*.py"):
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in path.parts):
            continue

        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            print(f"Skipping (bad encoding): {path}")
            continue
        
        yield {
            "path": str(path.relative_to(root)),
            "content": content,
        }