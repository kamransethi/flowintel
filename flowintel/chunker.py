"""Structure-aware chunking: AST for code, heading/section trees for Markdown."""
from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path
from typing import Iterable

from .config import MAX_CHUNK_CHARS, MAX_FILE_BYTES, MIN_CHUNK_CHARS

SECRET_RE = re.compile(
    r"(^|/)([^/]*\.env(\..*)?|[^/]*\.(pem|key|p12|pfx)|"
    r"id_rsa[^/]*|id_ed25519[^/]*|\.npmrc|\.netrc|credentials\.json|"
    r"service-account[^/]*\.json|secrets?/.*)$",
    re.I,
)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
DOC_EXTS = {".md"}
CODE_EXTS = {".ts", ".tsx", ".js", ".cjs", ".mjs", ".jsx"}


def _tracked_files(repo: Path) -> list[str]:
    try:
        out = subprocess.run(
            ["git", "-c", f"safe.directory={repo}", "-C", str(repo), "ls-files", "-z"],
            check=True,
            capture_output=True,
        ).stdout
        files = [p for p in out.decode("utf-8", "replace").split("\0") if p]
    except Exception:
        files = []
        for p in repo.rglob("*"):
            if p.is_file():
                files.append(p.relative_to(repo).as_posix())
    return files


def indexed_files(repo: Path, corpus: dict | None = None) -> list[tuple[str, str]]:
    """Return (path, source_type) for tracked docs, specs and production code."""
    corpus = corpus or {}
    docs = corpus.get("docs") or {}
    specs = corpus.get("specs") or {}
    code_rules = corpus.get("code") or []

    doc_files = set(docs.get("files") or [])
    doc_prefixes = tuple(docs.get("prefixes") or ["docs/"])
    doc_exts = {e.lower() for e in (docs.get("extensions") or DOC_EXTS)}

    spec_prefixes = tuple(specs.get("prefixes") or ["specs/"])
    spec_exts = {e.lower() for e in (specs.get("extensions") or DOC_EXTS)}

    normalized_code_rules = [
        {
            "prefixes": tuple(rule.get("prefixes") or ()),
            "extensions": {e.lower() for e in (rule.get("extensions") or CODE_EXTS)},
            "exclude_contains": tuple(rule.get("exclude_contains") or ()),
        }
        for rule in code_rules
        if isinstance(rule, dict)
    ]

    result: list[tuple[str, str]] = []
    for rel in _tracked_files(repo):
        if SECRET_RE.search(rel):
            continue
        p = repo / rel
        if not p.is_file():
            continue
        if p.stat().st_size > MAX_FILE_BYTES:
            continue
        ext = p.suffix.lower()
        if (rel in doc_files or rel.startswith(doc_prefixes)) and ext in doc_exts:
            result.append((rel, "doc"))
        elif rel.startswith(spec_prefixes) and ext in spec_exts:
            result.append((rel, "spec"))
        else:
            for rule in normalized_code_rules:
                if (
                    rel.startswith(rule["prefixes"])
                    and ext in rule["extensions"]
                    and not any(part in rel for part in rule["exclude_contains"])
                ):
                    result.append((rel, "code"))
                    break
    return result


def file_sha(repo: Path, rel: str) -> str:
    h = hashlib.sha256()
    with (repo / rel).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:60] or "section"


def _split_long(text: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    if len(text) <= limit:
        return [text]
    parts: list[str] = []
    buf: list[str] = []
    size = 0
    for para in re.split(r"\n\s*\n", text):
        para = para.strip("\n")
        if not para:
            continue
        if len(para) > limit:
            if buf:
                parts.append("\n\n".join(buf))
                buf, size = [], 0
            lines = para.splitlines()
            cur: list[str] = []
            csize = 0
            for line in lines:
                if csize + len(line) + 1 > limit and cur:
                    parts.append("\n".join(cur))
                    cur, csize = [], 0
                cur.append(line)
                csize += len(line) + 1
            if cur:
                parts.append("\n".join(cur))
            continue
        if size + len(para) + 2 > limit and buf:
            parts.append("\n\n".join(buf))
            buf, size = [], 0
        buf.append(para)
        size += len(para) + 2
    if buf:
        parts.append("\n\n".join(buf))
    return parts


def chunk_markdown(rel: str, text: str, source_type: str) -> list[dict]:
    file_key = rel
    spec = None
    if source_type == "spec":
        bits = rel.split("/")
        spec = bits[1] if len(bits) > 1 else rel
    lines = text.replace("\r\n", "\n").splitlines()
    # Skip YAML frontmatter for body chunking but keep title metadata.
    title = ""
    start = 0
    if lines and lines[0].strip() == "---":
        for i in range(1, min(len(lines), 40)):
            if lines[i].strip() == "---":
                fm = lines[1:i]
                for row in fm:
                    m = re.match(r"\s*title:\s*[\"']?(.+?)[\"']?\s*$", row)
                    if m:
                        title = m.group(1)
                start = i + 1
                break
    stack: list[tuple[int, str]] = []
    sections: list[tuple[str, str]] = []
    cur_heading = title or Path(rel).stem
    cur_lines: list[str] = []
    in_fence = False

    def flush():
        nonlocal cur_lines
        if cur_lines:
            sections.append((cur_heading, "\n".join(cur_lines)))
            cur_lines = []

    for line in lines[start:]:
        if line.strip().startswith("```"):
            in_fence = not in_fence
        m = None if in_fence else HEADING_RE.match(line)
        if m:
            flush()
            level = len(m.group(1))
            name = m.group(2).strip()
            stack = [(lv, nm) for lv, nm in stack if lv < level]
            stack.append((level, name))
            cur_heading = " > ".join(nm for _, nm in stack)
            cur_lines = []
            if level == 1 and not title:
                title = name
            continue
        cur_lines.append(line)
    flush()

    title = title or Path(rel).stem
    out: list[dict] = []
    seen: dict[str, int] = {}
    for heading, body in sections:
        body = body.strip()
        prefix = f"# {heading}\n\n" if heading else ""
        if len(prefix) + len(body) < MIN_CHUNK_CHARS:
            continue
        for part_i, piece in enumerate(_split_long(body)):
            content = (prefix + piece).strip()
            if len(content) < MIN_CHUNK_CHARS:
                continue
            base_slug = _slug(heading)
            count = seen.get(base_slug, 0)
            seen[base_slug] = count + 1
            anchor = f"{base_slug}" + (f"-{count}" if count else "")
            if len(_split_long(body)) > 1:
                anchor += f"-p{part_i}"
            out.append(
                {
                    "source_path": rel,
                    "source_type": source_type,
                    "file_key": file_key,
                    "title": title,
                    "heading": heading,
                    "symbol": "",
                    "anchor": anchor,
                    "content": content,
                    "spec": spec,
                    "language": "markdown",
                }
            )
    if not out and text.strip():
        out.append(
            {
                "source_path": rel,
                "source_type": source_type,
                "file_key": file_key,
                "title": title,
                "heading": title,
                "symbol": "",
                "anchor": "root",
                "content": text[:MAX_CHUNK_CHARS],
                "spec": spec,
                "language": "markdown",
            }
        )
    return out


# --- AST-aware code chunking -------------------------------------------------

_PARSERS = {}


def _get_parser(ext: str):
    if ext in _PARSERS:
        return _PARSERS[ext]
    try:
        from tree_sitter import Language, Parser
    except Exception:
        _PARSERS[ext] = None
        return None
    try:
        if ext in {".ts", ".tsx"}:
            import tree_sitter_typescript as tsts

            lang = tsts.language_tsx() if ext == ".tsx" else tsts.language_typescript()
        else:
            import tree_sitter_javascript as tsjs

            lang = tsjs.language()
        parser = Parser(Language(lang))
    except Exception:
        parser = None
    _PARSERS[ext] = parser
    return parser


_DECL_TYPES = {
    "function_declaration",
    "class_declaration",
    "abstract_class_declaration",
    "interface_declaration",
    "type_alias_declaration",
    "enum_declaration",
    "lexical_declaration",
    "variable_declaration",
    "export_statement",
    "ambient_declaration",
    "namespace_export",
    "module",
    "expression_statement",
}


def _node_text(src: bytes, node) -> str:
    return src[node.start_byte : node.end_byte].decode("utf-8", "replace")


def _symbol_for(src: bytes, node) -> str:
    if node.type == "export_statement":
        for child in node.children:
            if child.type not in ("export", "default") and child.is_named:
                sym = _symbol_for(src, child)
                if sym:
                    return "export " + sym
    try:
        name_node = node.child_by_field_name("name")
        if name_node is not None:
            return _node_text(src, name_node).strip()
    except Exception:
        pass
    if node.type in ("lexical_declaration", "variable_declaration"):
        for child in node.children:
            if child.type == "variable_declarator":
                nm = child.child_by_field_name("name")
                if nm is not None:
                    return _node_text(src, nm).strip()
    return node.type


def _chunks_from_node(src: bytes, rel: str, node, prefix: str = "") -> list[dict]:
    text = _node_text(src, node).strip()
    if not text:
        return []
    sym = _symbol_for(src, node)
    if prefix:
        sym = f"{prefix}::{sym}"
    line_start = node.start_point[0] + 1
    line_end = node.end_point[0] + 1
    if len(text) <= MAX_CHUNK_CHARS:
        return [
            {
                "source_path": rel,
                "source_type": "code",
                "file_key": rel,
                "title": sym,
                "heading": "",
                "symbol": sym,
                "anchor": f"L{line_start}-L{line_end}",
                "content": text,
                "spec": None,
                "language": Path(rel).suffix.lstrip("."),
                "line_start": line_start,
                "line_end": line_end,
            }
        ]
    # Large class/interface: split by methods/members, keeping a short header.
    body_node = None
    for child in node.children:
        if child.type in ("class_body", "interface_body", "declaration_list", "object_type"):
            body_node = child
            break
    if body_node is not None:
        header = text[:300]
        out = []
        for member in body_node.named_children:
            mtext = _node_text(src, member).strip()
            if not mtext:
                continue
            msym = _symbol_for(src, member)
            full = f"{prefix + '::' if prefix else ''}{msym}"
            for sub in _split_long(mtext):
                content = (header + "\n...\n" + sub).strip()
                out.append(
                    {
                        "source_path": rel,
                        "source_type": "code",
                        "file_key": rel,
                        "title": full,
                        "heading": "",
                        "symbol": full,
                        "anchor": f"L{member.start_point[0] + 1}-L{member.end_point[0] + 1}",
                        "content": content,
                        "spec": None,
                        "language": Path(rel).suffix.lstrip("."),
                        "line_start": member.start_point[0] + 1,
                        "line_end": member.end_point[0] + 1,
                    }
                )
        if out:
            return out
    return [
        {
            "source_path": rel,
            "source_type": "code",
            "file_key": rel,
            "title": sym,
            "heading": "",
            "symbol": sym,
            "anchor": f"L{line_start}-L{line_end}",
            "content": piece,
            "spec": None,
            "language": Path(rel).suffix.lstrip("."),
            "line_start": line_start,
            "line_end": line_end,
        }
        for piece in _split_long(text)
    ]


def chunk_code(rel: str, text: str) -> list[dict]:
    ext = Path(rel).suffix.lower()
    source_bytes = text.encode("utf-8", "replace")
    parser = _get_parser(ext)
    chunks: list[dict] = []
    if parser is not None:
        try:
            tree = parser.parse(source_bytes)
            root = tree.root_node
            seen_ranges: set[tuple[int, int]] = set()
            for node in root.children:
                if not node.is_named:
                    continue
                # Include immediately preceding comment siblings with the declaration.
                is_decl = node.type in _DECL_TYPES
                if node.type == "export_statement":
                    is_decl = any(c.type in _DECL_TYPES for c in node.children)
                if not is_decl:
                    continue
                chunks.extend(_chunks_from_node(source_bytes, rel, node))
                seen_ranges.add((node.start_byte, node.end_byte))
            if not chunks:
                chunks.extend(_chunks_from_node(source_bytes, rel, root))
        except Exception:
            chunks = []
    if not chunks:
        for i, piece in enumerate(_split_long(text)):
            chunks.append(
                {
                    "source_path": rel,
                    "source_type": "code",
                    "file_key": rel,
                    "title": Path(rel).stem,
                    "heading": "",
                    "symbol": Path(rel).stem,
                    "anchor": f"file-{i}",
                    "content": piece,
                    "spec": None,
                    "language": ext.lstrip("."),
                }
            )
    seen: set[tuple[str, str]] = set()
    unique: list[dict] = []
    for c in chunks:
        key = (c.get("anchor", ""), c["content"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(c)
    return unique


def iter_chunks(repo: Path, corpus: dict | None = None) -> tuple[list[dict], dict[str, str]]:
    """Chunk every indexed tracked file; return chunks and path->sha256."""
    chunks: list[dict] = []
    hashes: dict[str, str] = {}
    for rel, source_type in indexed_files(repo, corpus):
        path = repo / rel
        try:
            raw = path.read_bytes()
            text = raw.decode("utf-8", "replace")
        except Exception:
            continue
        hashes[rel] = hashlib.sha256(raw).hexdigest()
        if source_type == "code":
            chunks.extend(chunk_code(rel, text))
        else:
            chunks.extend(chunk_markdown(rel, text, source_type))
    return chunks, hashes


def chunk_file(repo: Path, rel: str, source_type: str) -> tuple[list[dict], str]:
    raw = (repo / rel).read_bytes()
    text = raw.decode("utf-8", "replace")
    sha = hashlib.sha256(raw).hexdigest()
    if source_type == "code":
        return chunk_code(rel, text), sha
    return chunk_markdown(rel, text, source_type), sha
