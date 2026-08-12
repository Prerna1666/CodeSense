"""
chunker.py — turns raw file content into chunks using Python's ast module.
One chunk per function/method/class definition, plus module-level constants
and the module docstring. Not fixed line counts.
Stays dumb like ingest.py: takes (path, content) in, returns a list of chunk dicts out.

Known, deliberate limitation: functions/classes NESTED inside another function
(e.g. a helper `def` written inside a function body) are not chunked as
separate entries — they remain embedded in their parent function's chunk text
and aren't independently retrievable. Checked against real httpx source:
this occurs 5 times total across the whole codebase (vs. 84 module-level
constants), so the complexity of a fully recursive chunker isn't worth it
for this project. Revisit if pointed at a codebase with heavier use of
closures/nested helpers.
"""

import ast

FUNC_NODE_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef)
DOCSTRING_CAPABLE_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)
MIN_LINES = 5
MAX_LINES = 80


def parse_file(content: str):
    """Parse source text into an AST. Returns None if the file has a syntax error."""
    try:
        return ast.parse(content)
    except SyntaxError:
        return None


def get_assign_name(node):
    """Best-effort name extraction for Assign/AnnAssign nodes, e.g. X = 1 -> 'X'."""
    if isinstance(node, ast.AnnAssign):
        return node.target.id if isinstance(node.target, ast.Name) else "unknown_assign"
    if isinstance(node, ast.Assign):
        names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        return "+".join(names) if names else "unknown_assign"
    return "unknown_assign"


def extract_nodes(tree: ast.AST):
    """
    Collect (node, parent_class_name) pairs at the boundary we want to chunk:
      - top-level functions/classes -> methods inside classes, parent_class=<ClassName>
      - top-level functions -> parent_class=None
      - top-level module-level constants (Assign/AnnAssign) -> parent_class=None
    We don't collect the ClassDef node itself when it has methods, since that
    would double-chunk it (see nodes_to_chunks/split logic).
    ast.walk() is breadth-first (not file order) and flattens nesting, so we do
    our own shallow traversal and sort by line number to restore file order.
    """
    entries = []
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, FUNC_NODE_TYPES):
            entries.append((node, None))
        elif isinstance(node, ast.ClassDef):
            methods = [n for n in node.body if isinstance(n, FUNC_NODE_TYPES)]
            if methods:
                for m in methods:
                    entries.append((m, node.name))
            else:
                entries.append((node, None))  # e.g. a plain dataclass with no methods
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            entries.append((node, None))

    entries.sort(key=lambda pair: pair[0].lineno)  # restore real file order
    return entries


def get_start_line(node):
    """Real start line, accounting for decorators sitting above node.lineno.
    Assign/AnnAssign nodes don't have decorator_list, so guard with getattr."""
    decorators = getattr(node, "decorator_list", None)
    return decorators[0].lineno if decorators else node.lineno


def slice_text(source_lines: list[str], start: int, end: int) -> str:
    return "\n".join(source_lines[start - 1:end])  # lineno is 1-indexed


def make_chunk_dict(path, chunk_id, start, end, node_type, name, parent_class,
                     source_lines, docstring=None):
    qualified_name = f"{parent_class}.{name}" if parent_class else name
    return {
        "chunk_id": chunk_id,
        "path": path,
        "start_line": start,
        "end_line": end,
        "node_type": node_type,
        "name": name,
        "parent_class": parent_class,
        "qualified_name": qualified_name,
        "docstring": docstring,
        "text": slice_text(source_lines, start, end),
    }


def split_oversized_node(node, parent_class, source_lines, path, chunk_id_prefix):
    """
    If a node's body is too long, split it into one chunk per top-level
    statement inside its body instead of one giant chunk. Each sub-chunk
    still cites the parent node's name so it's traceable. Docstring is
    left as None here since a split fragment isn't the whole function/class
    the docstring describes (though the docstring line itself will still
    appear naturally inside part0's sliced text).
    """
    sub_chunks = []
    for j, stmt in enumerate(node.body):
        if not hasattr(stmt, "lineno"):
            continue  # skip statements without line info (rare edge cases)
        start = stmt.lineno
        end = stmt.end_lineno
        sub_chunks.append(make_chunk_dict(
            path=path,
            chunk_id=f"{chunk_id_prefix}::part{j}",
            start=start,
            end=end,
            node_type=type(node).__name__ + "(split)",
            name=node.name,
            parent_class=parent_class,
            source_lines=source_lines,
            docstring=None,
        ))
    return sub_chunks


def nodes_to_chunks(entries, source_lines, path):
    """Convert (node, parent_class) entries into chunk dicts, splitting oversized ones."""
    chunks = []
    for i, (node, parent_class) in enumerate(entries):
        start = get_start_line(node)
        end = node.end_lineno
        size = end - start
        is_callable = isinstance(node, FUNC_NODE_TYPES + (ast.ClassDef,))

        # skip trivial one-line defs (e.g. `def foo(self): pass`), but NOT
        # constants — a single-line constant (size == 0) is the normal case
        # and should still become a chunk (it'll likely get merged next).
        if is_callable and size < 1:
            continue

        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            name = get_assign_name(node)
            node_type = type(node).__name__
        else:
            name = node.name
            node_type = type(node).__name__

        chunk_id = f"{path}::{name}::{i}"

        if is_callable and size > MAX_LINES:
            chunks.extend(split_oversized_node(node, parent_class, source_lines, path, chunk_id))
        else:
            docstring = ast.get_docstring(node) if isinstance(node, DOCSTRING_CAPABLE_TYPES) else None
            chunks.append(make_chunk_dict(
                path=path, chunk_id=chunk_id, start=start, end=end,
                node_type=node_type, name=name,
                parent_class=parent_class, source_lines=source_lines,
                docstring=docstring,
            ))
    return chunks


def merge_small_chunks(chunks):
    """
    Second pass over the finished chunk list: buffer consecutive small chunks
    and merge them into one combined chunk once the buffer crosses MIN_LINES.
    Only merges chunks that share the same parent_class, so we never combine
    methods from two different classes (or a method with an unrelated
    top-level function/constant) into one misleading chunk.
    """
    merged = []
    buffer = []
    buffer_lines = 0

    def flush_buffer():
        if not buffer:
            return
        if len(buffer) == 1:
            # nothing to actually merge with — keep the original chunk
            # unchanged, don't mislabel it as "merged" or drop its docstring
            merged.append(buffer[0])
            return
        combined_text = "\n\n".join(c["text"] for c in buffer)
        parent_class = buffer[0]["parent_class"]
        names = "+".join(c["name"] for c in buffer)
        merged.append({
            "chunk_id": "+".join(c["chunk_id"] for c in buffer),
            "path": buffer[0]["path"],
            "start_line": buffer[0]["start_line"],
            "end_line": buffer[-1]["end_line"],
            "node_type": "merged",
            "name": names,
            "parent_class": parent_class,
            "qualified_name": f"{parent_class}.{names}" if parent_class else names,
            "docstring": None,
            "text": combined_text,
        })

    for c in chunks:
        size = c["end_line"] - c["start_line"]
        same_parent_as_buffer = buffer and buffer[0]["parent_class"] == c["parent_class"]

        if size < MIN_LINES and (not buffer or same_parent_as_buffer):
            buffer.append(c)
            buffer_lines += size
            if buffer_lines >= MIN_LINES:
                flush_buffer()
                buffer, buffer_lines = [], 0
        else:
            flush_buffer()
            buffer, buffer_lines = [], 0
            if size < MIN_LINES:
                buffer.append(c)
                buffer_lines = size
            else:
                merged.append(c)

    flush_buffer()  # leftover small chunks at the end of the file
    return merged


def build_module_docstring_chunk(tree, path, source_lines):
    """
    If the file has a module-level docstring (the very first statement in
    the file, before any imports/code), return it as its own chunk. Returns
    None if there isn't one.
    """
    docstring = ast.get_docstring(tree)
    if not docstring:
        return None
    first_stmt = tree.body[0]  # the Expr node holding the docstring
    return make_chunk_dict(
        path=path,
        chunk_id=f"{path}::__module_docstring__",
        start=first_stmt.lineno,
        end=first_stmt.end_lineno,
        node_type="ModuleDocstring",
        name="__module_docstring__",
        parent_class=None,
        source_lines=source_lines,
        docstring=docstring,
    )


def chunk_file(path: str, content: str):
    """
    Take one file's path + content, return a list of chunk dicts.
    Skips files that fail to parse.
    """
    tree = parse_file(content)
    if tree is None:
        print(f"Skipping (syntax error): {path}")
        return []

    source_lines = content.splitlines()
    entries = extract_nodes(tree)
    chunks = nodes_to_chunks(entries, source_lines, path)
    chunks = merge_small_chunks(chunks)

    module_chunk = build_module_docstring_chunk(tree, path, source_lines)
    if module_chunk:
        chunks.insert(0, module_chunk)

    return chunks