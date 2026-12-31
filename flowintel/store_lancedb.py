"""LanceDB comparison store (vector + native FTS, RRF fused the same way)."""
from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa

from .store_sqlite import rrf_fuse

SCHEMA_FIELDS = ["chunk_id", "source_path", "source_type", "title", "heading", "symbol", "anchor", "spec", "content", "capability_id"]


def build_lancedb(path: Path, chunks: list[dict], vectors: np.ndarray) -> int:
    import lancedb

    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    dim = int(vectors.shape[1])
    db = lancedb.connect(str(path))
    fields = []
    arrays = []
    for f in SCHEMA_FIELDS:
        fields.append(pa.field(f, pa.string()))
        arrays.append(pa.array([str((c.get(f) if c.get(f) is not None else "")) for c in chunks], type=pa.string()))
    fts_texts = [
        "\n".join(
            [
                str(c.get("source_path", "")),
                str(c.get("title", "")),
                str(c.get("heading", "")),
                str(c.get("symbol", "")),
                str(c.get("content", "")),
            ]
        )
        for c in chunks
    ]
    fields.append(pa.field("fts_text", pa.string()))
    arrays.append(pa.array(fts_texts, type=pa.string()))
    fields.append(pa.field("vector", pa.list_(pa.float32(), dim)))
    arrays.append(pa.FixedSizeListArray.from_arrays(pa.array(np.asarray(vectors, dtype="float32").reshape(-1)), dim))
    table = db.create_table("chunks", data=pa.Table.from_arrays(arrays, schema=pa.schema(fields)))
    table.create_fts_index("fts_text", replace=True)
    return table.count_rows()


def _filter_types(rows: list[dict], types: list[str] | None) -> list[dict]:
    if not types:
        return rows
    return [r for r in rows if r.get("source_type") in types]


def lancedb_dense_search(table, query_vec: np.ndarray, types: list[str] | None, k: int) -> list[dict]:
    rows = table.search(np.asarray(query_vec, dtype="float32")).limit(max(k * 3, k)).to_list()
    rows = _filter_types(rows, types)
    out = []
    for rank, r in enumerate(rows[:k], start=1):
        item = dict(r)
        item["_distance"] = float(r.get("_distance", 1.0 - rank * 0.001))
        out.append(item)
    return out


def lancedb_bm25_search(table, query: str, types: list[str] | None, k: int) -> list[dict]:
    safe = " ".join(re.findall(r"[A-Za-z0-9_]+", query))
    if not safe:
        return []
    try:
        rows = table.search(safe, query_type="fts").limit(max(k * 3, k)).to_list()
    except Exception:
        return []
    rows = _filter_types(rows, types)
    out = []
    for r in rows[:k]:
        item = dict(r)
        item["_bm25"] = float(r.get("_score", 0.0))
        out.append(item)
    return out


def lancedb_hybrid_search(
    table,
    query: str,
    query_vec: np.ndarray,
    types: list[str] | None = None,
    limit: int = 30,
    dense_k: int = 80,
    bm25_k: int = 80,
    boost_weights: dict[str, float] | None = None,
    rrf_k: int = 60,
) -> list[dict]:
    dense = lancedb_dense_search(table, query_vec, types, dense_k)
    bm25 = lancedb_bm25_search(table, query, types, bm25_k)
    return rrf_fuse(dense, bm25, limit=limit, boost_weights=boost_weights, rrf_k=rrf_k)
