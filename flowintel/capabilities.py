"""Generic capability registry loading, verification and chunking."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .config import ProjectConfig


def load_registry(config: ProjectConfig, repo: Path | None = None) -> list[dict]:
    """Read the project's committed capability registry JSON when present."""
    path = config.registry_path
    if path is None or not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    entries: list[dict] = []
    for e in data:
        if not isinstance(e, dict):
            continue
        if any(
            k not in e or not e.get(k)
            for k in config.registry_required_fields
            if k != "screenshots"
        ):
            continue
        if not all(isinstance(e.get(k), list) for k in ("code_paths", "doc_links", "screenshots")):
            continue
        if "keywords" in e and not isinstance(e["keywords"], list):
            e = {**e, "keywords": []}
        entries.append(dict(e))
    return entries


def verify_capabilities(entries: list[dict], repo: Path, required_fields: tuple[str, ...] | None = None) -> list[str]:
    """Return missing-path problems for every registry entry (empty = verified)."""
    errors: list[str] = []
    seen: set[str] = set()
    for e in entries:
        cid = e.get("id", "(missing id)")
        if cid in seen:
            errors.append(f"{cid}: duplicate id")
        seen.add(cid)
        if not e.get("description") or not e.get("spec"):
            errors.append(f"{cid}: missing description or spec")
        for rel in [
            *(e.get("code_paths") or []),
            e.get("spec", ""),
            *(e.get("doc_links") or []),
            *(e.get("screenshots") or []),
        ]:
            if rel and not (repo / rel).exists():
                errors.append(f"{cid}: missing path {rel}")
    return errors


def build_capabilities(config: ProjectConfig, repo: Path | None = None) -> list[dict]:
    repo = Path(repo or config.repo)
    entries = load_registry(config, repo)
    for e in entries:
        e["search_text"] = capability_text(e)
    return entries


def capability_text(e: dict) -> str:
    parts = [
        f"Feature: {e['feature']}",
        e.get("kind", ""),
        e.get("stem", ""),
        e["description"],
        "Keywords: " + " ".join(e.get("keywords", [])),
        "Code: " + " ".join(e.get("code_paths", [])),
        "Spec: " + e.get("spec", ""),
        "Docs: " + " ".join(e.get("doc_links", [])),
        "Related specs: " + " ".join(e.get("related_specs", [])),
        "Screenshots: " + " ".join(e.get("screenshots", [])),
    ]
    return "\n".join(x for x in parts if x).strip()


def capability_chunks(capabilities: list[dict]) -> list[dict]:
    chunks = []
    for e in capabilities:
        text = e.get("search_text") or capability_text(e)
        chunks.append(
            {
                "source_path": e["spec"],
                "source_type": "capability",
                "file_key": "capabilities/registry.json",
                "title": e["feature"],
                "heading": e["id"],
                "symbol": e["id"],
                "anchor": f"capability:{e['id']}",
                "content": text,
                "spec": e["spec"],
                "language": "capability",
                "capability_id": e["id"],
            }
        )
    return chunks


def registry_sha(capabilities: list[dict]) -> str:
    payload = json.dumps(
        [{k: v for k, v in e.items() if k != "search_text"} for e in capabilities],
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()
