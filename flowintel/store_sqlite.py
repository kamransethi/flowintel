"""sqlite-vec + FTS5 store (chosen) and shared hybrid/RRF helpers."""
from __future__ import annotations

import json
import re
import sqlite3
import struct
from pathlib import Path

import numpy as np

try:
    import sqlite_vec
except Exception:  # pragma: no cover
    sqlite_vec = None

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "is",
    "are", "do", "does", "how", "what", "why", "when", "where", "which", "who",
    "can", "i", "my", "me", "we", "you", "it", "this", "that", "be", "from",
    "about", "work", "works", "use", "using", "used", "into", "by", "as",
}


def _pack(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype="<f4").tobytes()


def _unpack(blob: bytes, dim: int) -> np.ndarray:
    return np.frombuffer(blob, dtype="<f4").copy().reshape(dim)


def load_sqlite_vec(conn: sqlite3.Connection) -> None:
    if sqlite_vec is None:
        raise RuntimeError("sqlite_vec not installed")
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)


def open_db(path: Path, readonly: bool = True) -> sqlite3.Connection:
    if readonly:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
    else:
        conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    load_sqlite_vec(conn)
    return conn


def create_schema(conn: sqlite3.Connection, dim: int) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS chunks (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          chunk_id TEXT UNIQUE NOT NULL,
          file_key TEXT NOT NULL,
          source_path TEXT NOT NULL,
          source_type TEXT NOT NULL,
          title TEXT NOT NULL,
          heading TEXT NOT NULL,
          symbol TEXT NOT NULL,
          anchor TEXT NOT NULL,
          spec TEXT,
          content TEXT NOT NULL,
          content_hash TEXT NOT NULL,
          capability_id TEXT,
          line_start INTEGER,
          line_end INTEGER
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file_key);
        CREATE INDEX IF NOT EXISTS idx_chunks_type ON chunks(source_type);
        """
    )
    conn.execute(
        f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(embedding float[{dim}] distance_metric=cosine)"
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS fts_chunks USING fts5(
          chunk_id UNINDEXED, content, title, heading, symbol, source_path,
          tokenize='porter unicode61'
        )
        """
    )
    conn.commit()


def set_meta(conn: sqlite3.Connection, key: str, value) -> None:
    conn.execute(
        "INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, json.dumps(value)),
    )


def get_meta(conn: sqlite3.Connection) -> dict:
    out = {}
    for row in conn.execute("SELECT key, value FROM meta"):
        try:
            out[row["key"]] = json.loads(row["value"])
        except Exception:
            out[row["key"]] = row["value"]
    return out


def add_chunks(conn: sqlite3.Connection, chunks: list[dict], vectors: np.ndarray) -> None:
    if not chunks:
        return
    if len(chunks) != len(vectors):
        raise ValueError(f"chunks/vectors mismatch: {len(chunks)} vs {len(vectors)}")
    for chunk, vec in zip(chunks, vectors):
        cur = conn.execute(
            """
            INSERT INTO chunks(chunk_id,file_key,source_path,source_type,title,heading,symbol,anchor,
                               spec,content,content_hash,capability_id,line_start,line_end)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                chunk["chunk_id"], chunk["file_key"], chunk["source_path"], chunk["source_type"],
                chunk.get("title", ""), chunk.get("heading", ""), chunk.get("symbol", ""),
                chunk.get("anchor", ""), chunk.get("spec"), chunk["content"], chunk["content_hash"],
                chunk.get("capability_id"), chunk.get("line_start"), chunk.get("line_end"),
            ),
        )
        rowid = cur.lastrowid
        conn.execute("INSERT INTO vec_chunks(rowid,embedding) VALUES(?,?)", (rowid, _pack(vec)))
        conn.execute(
            "INSERT INTO fts_chunks(chunk_id,content,title,heading,symbol,source_path) VALUES(?,?,?,?,?,?)",
            (
                chunk["chunk_id"], chunk["content"], chunk.get("title", ""),
                chunk.get("heading", ""), chunk.get("symbol", ""), chunk["source_path"],
            ),
        )


def delete_file(conn: sqlite3.Connection, file_key: str) -> int:
    rows = conn.execute("SELECT id, chunk_id FROM chunks WHERE file_key=?", (file_key,)).fetchall()
    if not rows:
        return 0
    ids = [r["id"] for r in rows]
    cids = [r["chunk_id"] for r in rows]
    conn.executemany("DELETE FROM vec_chunks WHERE rowid=?", [(i,) for i in ids])
    conn.executemany("DELETE FROM fts_chunks WHERE chunk_id=?", [(c,) for c in cids])
    conn.executemany("DELETE FROM chunks WHERE id=?", [(i,) for i in ids])
    return len(rows)


def fts_query(text: str, stopwords: set[str] | tuple[str, ...] | None = None) -> str:
    ignored = STOPWORDS | set(stopwords or ())
    tokens = []
    seen = set()
    for tok in re.findall(r"[A-Za-z0-9_]+", text.lower()):
        if len(tok) < 2 or tok in ignored or tok in seen:
            continue
        seen.add(tok)
        tokens.append(tok)
        if len(tokens) >= 24:
            break
    return " OR ".join(f'"{t}"' for t in tokens)


def dense_search(conn: sqlite3.Connection, query_vec: np.ndarray, types: list[str] | None, k: int) -> list[dict]:
    rows = conn.execute(
        "SELECT rowid, distance FROM vec_chunks WHERE embedding MATCH ? AND k = ?",
        (_pack(query_vec), max(k * 3, k)),
    ).fetchall()
    if not rows:
        return []
    ids = [r["rowid"] for r in rows]
    dist = {r["rowid"]: float(r["distance"]) for r in rows}
    placeholders = ",".join("?" for _ in ids)
    sql = f"SELECT * FROM chunks WHERE id IN ({placeholders})"
    params: list = list(ids)
    if types:
        sql += f" AND source_type IN ({','.join('?' for _ in types)})"
        params.extend(types)
    out = []
    for r in conn.execute(sql, params):
        d = dist.get(r["id"])
        if d is None:
            continue
        row = dict(r)
        row["_distance"] = d
        out.append(row)
    out.sort(key=lambda x: x["_distance"])
    return out[:k]


def bm25_search(
    conn: sqlite3.Connection,
    query: str,
    types: list[str] | None,
    k: int,
    stopwords: set[str] | tuple[str, ...] | None = None,
) -> list[dict]:
    q = fts_query(query, stopwords=stopwords)
    if not q:
        return []
    try:
        rows = conn.execute(
            "SELECT chunk_id, bm25(fts_chunks, 1.0, 0.6, 0.4, 0.4, 0.5) AS score "
            "FROM fts_chunks WHERE fts_chunks MATCH ? ORDER BY score LIMIT ?",
            (q, max(k * 3, k)),
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    if not rows:
        return []
    cids = [r["chunk_id"] for r in rows]
    scores = {r["chunk_id"]: float(r["score"]) for r in rows}
    placeholders = ",".join("?" for _ in cids)
    sql = f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})"
    params: list = list(cids)
    if types:
        sql += f" AND source_type IN ({','.join('?' for _ in types)})"
        params.extend(types)
    out = []
    for r in conn.execute(sql, params):
        row = dict(r)
        row["_bm25"] = scores.get(r["chunk_id"], 0.0)
        out.append(row)
    out.sort(key=lambda x: x["_bm25"])
    return out[:k]


def rrf_fuse(
    dense: list[dict],
    bm25: list[dict],
    limit: int = 30,
    boost_weights: dict[str, float] | None = None,
    rrf_k: int = 60,
) -> list[dict]:
    boost_weights = boost_weights or {}
    merged: dict[str, dict] = {}
    for rank, row in enumerate(dense, start=1):
        key = row["chunk_id"]
        item = merged.setdefault(key, {**row, "_rrf": 0.0, "_dense_rank": None, "_bm25_rank": None})
        item["_rrf"] += 1.0 / (rrf_k + rank)
        item["_dense_rank"] = rank
    for rank, row in enumerate(bm25, start=1):
        key = row["chunk_id"]
        item = merged.setdefault(key, {**row, "_rrf": 0.0, "_dense_rank": None, "_bm25_rank": None})
        item["_rrf"] += 1.0 / (rrf_k + rank)
        item["_bm25_rank"] = rank
    for item in merged.values():
        weight = float(boost_weights.get(item["source_type"], 1.0))
        if weight != 1.0:
            item["_rrf"] *= weight
    return sorted(merged.values(), key=lambda x: x["_rrf"], reverse=True)[:limit]


def hybrid_search(
    conn: sqlite3.Connection,
    query: str,
    query_vec: np.ndarray,
    types: list[str] | None = None,
    limit: int = 30,
    dense_k: int = 80,
    bm25_k: int = 80,
    boost_weights: dict[str, float] | None = None,
    rrf_k: int = 60,
    stopwords: set[str] | tuple[str, ...] | None = None,
) -> list[dict]:
    dense = dense_search(conn, query_vec, types, dense_k)
    bm25 = bm25_search(conn, query, types, bm25_k, stopwords=stopwords)
    return rrf_fuse(dense, bm25, limit=limit, boost_weights=boost_weights, rrf_k=rrf_k)


def export_chunks_and_vectors(path: Path) -> tuple[list[dict], np.ndarray, int]:
    conn = open_db(path, readonly=True)
    try:
        meta = get_meta(conn)
        dim = int(meta["dim"])
        rows = conn.execute(
            "SELECT c.*, v.embedding AS vec FROM chunks c JOIN vec_chunks v ON v.rowid = c.id ORDER BY c.id"
        ).fetchall()
        chunks = []
        vecs = []
        for r in rows:
            d = dict(r)
            vecs.append(_unpack(d.pop("vec"), dim))
            chunks.append(d)
        return chunks, np.vstack(vecs) if vecs else np.zeros((0, dim), np.float32), dim
    finally:
        conn.close()
