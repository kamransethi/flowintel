"""Versioned index builds, hash-incremental refresh and atomic activation."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .capabilities import build_capabilities, capability_chunks, registry_sha
from .chunker import chunk_file, indexed_files, iter_chunks
from .config import ProjectConfig
from .models import Embedder, get_embedder
from .store_sqlite import add_chunks, create_schema, delete_file, get_meta, open_db, set_meta

SCHEMA_VERSION = 1
CAP_FILE_KEY = "capabilities/registry.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", f"safe.directory={repo}", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def repo_state(repo: Path, branch: str = "develop", fetch: bool = False) -> dict:
    if fetch:
        try:
            _git(repo, "fetch", "origin", branch, "--quiet")
        except Exception:
            pass
    sha = _git(repo, "rev-parse", "HEAD")
    try:
        current_branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    except Exception:
        current_branch = "?"
    try:
        dirty = bool(_git(repo, "status", "--porcelain"))
    except Exception:
        dirty = False
    try:
        origin_sha = _git(repo, "rev-parse", f"origin/{branch}")
    except Exception:
        origin_sha = None
    return {"sha": sha, "branch": current_branch, "dirty": dirty, "origin_develop": origin_sha}


def _prepare(chunks: list[dict]) -> list[dict]:
    out: list[dict] = []
    seen: set[str] = set()
    for c in chunks:
        content_hash = hashlib.sha256(c["content"].encode("utf-8")).hexdigest()
        cid = hashlib.sha1(
            f"{c['source_path']}:{c.get('anchor', '')}:{content_hash}".encode()
        ).hexdigest()[:24]
        chunk_id = f"c_{cid}"
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        c["content_hash"] = content_hash
        c["chunk_id"] = chunk_id
        out.append(c)
    return out


def _activate(version_dir: Path, index_dir: Path) -> None:
    current = index_dir / "current"
    index_dir.mkdir(parents=True, exist_ok=True)
    rel_target = version_dir.relative_to(index_dir)
    tmp = index_dir / f".current.{os.getpid()}.tmp"
    if tmp.exists() or tmp.is_symlink():
        tmp.unlink()
    os.symlink(str(rel_target), tmp)
    os.replace(tmp, current)


def _version_dir(index_dir: Path, sha: str) -> tuple[str, Path]:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = f"{sha[:12]}-{stamp}"
    version_id = base
    n = 2
    while True:
        vdir = index_dir / "versions" / version_id
        try:
            vdir.mkdir(parents=True, exist_ok=False)
            return version_id, vdir
        except FileExistsError:
            version_id = f"{base}-{n}"
            n += 1


def _write_sidecars(vdir: Path, meta: dict, capabilities: list[dict]) -> None:
    (vdir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    slim = [{k: v for k, v in c.items() if k != "search_text"} for c in capabilities]
    (vdir / "capabilities.json").write_text(json.dumps(slim, indent=2, ensure_ascii=False), encoding="utf-8")


def full_build(
    config: ProjectConfig,
    model_key: str | None = None,
    trigger: str = "manual",
    capabilities_only: bool = False,
    repo: Path | None = None,
    index_dir: Path | None = None,
) -> dict:
    repo = Path(repo or config.repo)
    index_dir = Path(index_dir or config.index_dir)
    model_key = model_key or config.default_model
    t0 = time.time()
    state = repo_state(repo, branch=config.branch)
    caps = build_capabilities(config, repo)
    cap_chunks = capability_chunks(caps)
    if capabilities_only:
        chunks = []
        manifest = {CAP_FILE_KEY: registry_sha(caps)}
    else:
        chunks, manifest = iter_chunks(repo, config.corpus)
        manifest[CAP_FILE_KEY] = registry_sha(caps)
    all_chunks = _prepare(cap_chunks + chunks)
    embedder = get_embedder(config, model_key)
    print(
        f"[build] {len(all_chunks)} chunks from {len(manifest)} files; "
        f"embedding with {embedder.model_name} ({embedder.dim}d)",
        file=sys.stderr,
        flush=True,
    )
    t_embed = time.time()
    vectors = embedder.embed_passages_cached([c["content"] for c in all_chunks], progress=True)
    embed_s = time.time() - t_embed
    version_id, vdir = _version_dir(index_dir, state["sha"])
    db_path = vdir / "index.sqlite"
    conn = open_db(db_path, readonly=False)
    create_schema(conn, embedder.dim)
    add_chunks(conn, all_chunks, vectors)
    meta = {
        "schema_version": SCHEMA_VERSION,
        "indexed_develop_sha": state["sha"],
        "indexed_branch": state["branch"],
        "origin_develop_sha": state["origin_develop"],
        "dirty_at_index": state["dirty"],
        "indexed_at": _now(),
        "model_key": embedder.key,
        "model_name": embedder.model_name,
        "dim": embedder.dim,
        "store": "sqlite-vec+fts5",
        "version": version_id,
        "trigger": trigger,
        "file_count": len(manifest),
        "chunk_count": len(all_chunks),
        "changed_files": manifest and ["*full*"] or [],
        "embed_seconds": round(embed_s, 2),
        "build_seconds": round(time.time() - t0, 2),
    }
    set_meta(conn, "files", manifest)
    for k, v in meta.items():
        set_meta(conn, k, v)
    conn.commit()
    conn.close()
    _write_sidecars(vdir, meta, caps)
    _activate(vdir, index_dir)
    meta = {
        **meta,
        "index_dir": str(vdir),
        "index_bytes": sum(p.stat().st_size for p in vdir.iterdir() if p.is_file()),
    }
    return meta


def _read_current_meta(index_dir: Path) -> tuple[Path | None, dict | None]:
    current = index_dir / "current"
    if not current.exists():
        return None, None
    vdir = current.resolve()
    db = vdir / "index.sqlite"
    if not db.exists():
        return None, None
    conn = open_db(db, readonly=True)
    try:
        meta = get_meta(conn)
    finally:
        conn.close()
    return vdir, meta


def incremental_refresh(
    config: ProjectConfig,
    model_key: str | None = None,
    trigger: str = "manual",
    repo: Path | None = None,
    index_dir: Path | None = None,
) -> dict:
    repo = Path(repo or config.repo)
    index_dir = Path(index_dir or config.index_dir)
    t0 = time.time()
    cur_vdir, old_meta = _read_current_meta(index_dir)
    if old_meta is None or cur_vdir is None:
        return full_build(config, model_key or config.default_model, trigger, repo=repo, index_dir=index_dir)
    if model_key and model_key != old_meta.get("model_key"):
        return full_build(config, model_key, trigger, repo=repo, index_dir=index_dir)
    state = repo_state(repo, branch=config.branch)
    old_conn = open_db(cur_vdir / "index.sqlite", readonly=True)
    try:
        old_manifest: dict[str, str] = get_meta(old_conn)["files"]
    finally:
        old_conn.close()

    current_files = dict(indexed_files(repo, config.corpus))
    new_hashes: dict[str, str] = {}
    for rel in current_files:
        try:
            new_hashes[rel] = hashlib.sha256((repo / rel).read_bytes()).hexdigest()
        except Exception:
            pass
    caps = build_capabilities(config, repo)
    new_hashes[CAP_FILE_KEY] = registry_sha(caps)

    old_keys = set(old_manifest)
    new_keys = set(new_hashes)
    changed = sorted(k for k in new_keys & old_keys if old_manifest[k] != new_hashes[k])
    added = sorted(new_keys - old_keys)
    removed = sorted(old_keys - new_keys)
    changed_union = [k for k in changed + added if k != CAP_FILE_KEY]
    cap_changed = old_manifest.get(CAP_FILE_KEY) != new_hashes[CAP_FILE_KEY]

    if not changed and not added and not removed and state["sha"] == old_meta.get("indexed_develop_sha"):
        return {**old_meta, "noop": True, "changed_files": [], "refresh_seconds": round(time.time() - t0, 2)}

    version_id, vdir = _version_dir(index_dir, state["sha"])
    shutil.copy2(cur_vdir / "index.sqlite", vdir / "index.sqlite")
    conn = open_db(vdir / "index.sqlite", readonly=False)
    embedder = get_embedder(config, old_meta["model_key"])
    new_chunks: list[dict] = []
    for rel in changed_union:
        delete_file(conn, rel)
        if rel in current_files:
            file_chunks, _ = chunk_file(repo, rel, current_files[rel])
            new_chunks.extend(file_chunks)
    for rel in removed:
        if rel != CAP_FILE_KEY:
            delete_file(conn, rel)
    if cap_changed:
        delete_file(conn, CAP_FILE_KEY)
        new_chunks.extend(capability_chunks(caps))
    new_chunks = _prepare(new_chunks)
    if new_chunks:
        print(
            f"[refresh] {trigger}: embedding {len(new_chunks)} new chunks from "
            f"{len(changed_union) + (1 if cap_changed else 0)} changed file(s)",
            file=sys.stderr,
            flush=True,
        )
        vectors = embedder.embed_passages_cached([c["content"] for c in new_chunks], progress=False)
        add_chunks(conn, new_chunks, vectors)
    meta = {
        **old_meta,
        "indexed_develop_sha": state["sha"],
        "indexed_branch": state["branch"],
        "origin_develop_sha": state["origin_develop"],
        "dirty_at_index": state["dirty"],
        "indexed_at": _now(),
        "version": version_id,
        "trigger": trigger,
        "file_count": len(new_hashes),
        "chunk_count": conn.execute("SELECT count(*) FROM chunks").fetchone()[0],
        "changed_files": changed_union + ([CAP_FILE_KEY] if cap_changed else []),
        "added_files": [k for k in added if k != CAP_FILE_KEY],
        "removed_files": [k for k in removed if k != CAP_FILE_KEY],
        "refresh_seconds": round(time.time() - t0, 2),
    }
    set_meta(conn, "files", new_hashes)
    for k in (
        "indexed_develop_sha",
        "indexed_branch",
        "origin_develop_sha",
        "dirty_at_index",
        "indexed_at",
        "version",
        "trigger",
        "file_count",
        "chunk_count",
        "changed_files",
        "added_files",
        "removed_files",
        "refresh_seconds",
    ):
        set_meta(conn, k, meta.get(k))
    conn.commit()
    conn.close()
    _write_sidecars(vdir, meta, caps)
    _activate(vdir, index_dir)
    return {**meta, "index_dir": str(vdir), "noop": False}


def backstop_check(
    config: ProjectConfig,
    trigger: str = "backstop",
    pull: bool = True,
    fetch: bool = True,
    repo: Path | None = None,
    index_dir: Path | None = None,
) -> dict:
    """SHA check: refresh when the project branch moved; optionally ff-pull a clean checkout."""
    repo = Path(repo or config.repo)
    index_dir = Path(index_dir or config.index_dir)
    state = repo_state(repo, branch=config.branch, fetch=fetch)
    cur_vdir, meta = _read_current_meta(index_dir)
    if meta is None:
        return full_build(config, config.default_model, trigger, repo=repo, index_dir=index_dir)
    indexed_sha = meta["indexed_develop_sha"]
    target_sha = state["origin_develop"] or state["sha"]
    pulled = False
    if (
        target_sha != indexed_sha
        and pull
        and state["branch"] == config.branch
        and not state["dirty"]
        and state["sha"] != target_sha
    ):
        try:
            _git(repo, "merge", "--ff-only", target_sha)
            pulled = True
            state = repo_state(repo, branch=config.branch)
        except Exception as e:
            return {
                "changed": False,
                "action": "pull-failed",
                "error": str(e),
                "indexed_develop_sha": indexed_sha,
                "head_sha": state["sha"],
                "origin_develop_sha": state["origin_develop"],
            }
    if state["sha"] == indexed_sha:
        return {
            "changed": False,
            "action": "noop",
            "indexed_develop_sha": indexed_sha,
            "head_sha": state["sha"],
            "origin_develop_sha": state["origin_develop"],
        }
    result = incremental_refresh(config, trigger=trigger, repo=repo, index_dir=index_dir)
    result["changed"] = True
    result["action"] = "refresh"
    result["pulled"] = pulled
    return result
