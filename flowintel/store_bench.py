"""Benchmark sqlite-vec+FTS5 against LanceDB on the same chunks/vectors."""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from .config import ProjectConfig, load_config
from .eval import load_questions, path_hit
from .models import get_embedder
from .store_lancedb import build_lancedb, lancedb_hybrid_search
from .store_sqlite import add_chunks, create_schema, hybrid_search, open_db


def _dir_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    arr = sorted(vals)
    idx = min(len(arr) - 1, max(0, int(round((p / 100.0) * (len(arr) - 1)))))
    return arr[idx]


def run_store_bench(config: ProjectConfig, export_dir: Path, out_path: Path, repeats: int = 3) -> dict:
    import lancedb

    export_dir = Path(export_dir)
    chunks = json.loads((export_dir / "chunks.json").read_text())
    vectors = np.load(export_dir / "vectors.npy")
    meta = json.loads((export_dir / "meta.json").read_text())
    model_key = meta["model_key"]
    metadata_dim = int(vectors.shape[1])
    questions = load_questions(config)
    emb = get_embedder(config, model_key)
    qvecs = emb.embed_queries([q["question"] for q in questions])
    work = Path("/tmp/flowintel-store-compare")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    # sqlite-vec + FTS5
    sqlite_dir = work / "sqlite"
    sqlite_dir.mkdir()
    sqlite_path = sqlite_dir / "index.sqlite"
    t0 = time.perf_counter()
    conn = open_db(sqlite_path, readonly=False)
    create_schema(conn, metadata_dim)
    add_chunks(conn, chunks, vectors)
    conn.commit()
    sqlite_build_s = time.perf_counter() - t0
    sqlite_size = _dir_size(sqlite_dir)
    conn.close()

    # LanceDB
    lance_dir = work / "lance"
    t0 = time.perf_counter()
    rows = build_lancedb(lance_dir, chunks, vectors)
    lance_build_s = time.perf_counter() - t0
    lance_size = _dir_size(lance_dir)
    db = lancedb.connect(str(lance_dir))
    table = db.open_table("chunks")

    conn = open_db(sqlite_path, readonly=True)
    for i in range(min(3, len(questions))):
        hybrid_search(
            conn, questions[i]["question"], qvecs[i], types=None, limit=30,
            boost_weights=config.boost_weights, rrf_k=config.rrf_k, stopwords=config.stopwords,
        )
        lancedb_hybrid_search(
            table, questions[i]["question"], qvecs[i], types=None, limit=30,
            boost_weights=config.boost_weights, rrf_k=config.rrf_k,
        )

    sqlite_dense_ms, sqlite_hybrid_ms, lance_dense_ms, lance_hybrid_ms = [], [], [], []
    store_hits = {"sqlite": [0, 0, 0], "lancedb": [0, 0, 0]}
    qcount = 0
    for rep in range(repeats):
        for qi, q in enumerate(questions):
            qvec = qvecs[qi]
            t0 = time.perf_counter()
            from .store_sqlite import dense_search

            ds = dense_search(conn, qvec, None, 80)
            t1 = time.perf_counter()
            sqlite_dense_ms.append((t1 - t0) * 1000)
            hs = hybrid_search(
                conn, q["question"], qvec, types=None, limit=30,
                boost_weights=config.boost_weights, rrf_k=config.rrf_k, stopwords=config.stopwords,
            )
            t2 = time.perf_counter()
            sqlite_hybrid_ms.append((t2 - t1) * 1000)

            from .store_lancedb import lancedb_dense_search

            t0 = time.perf_counter()
            ld = lancedb_dense_search(table, qvec, None, 80)
            t1 = time.perf_counter()
            lance_dense_ms.append((t1 - t0) * 1000)
            lh = lancedb_hybrid_search(
                table, q["question"], qvec, types=None, limit=30,
                boost_weights=config.boost_weights, rrf_k=config.rrf_k,
            )
            t2 = time.perf_counter()
            lance_hybrid_ms.append((t2 - t1) * 1000)
            if rep == 0:
                qcount += 1
                for name, rows_ in (("sqlite", hs), ("lancedb", lh)):
                    top3 = rows_[:3]
                    if any(path_hit(r["source_path"], q["expected"]) for r in top3):
                        store_hits[name][0] += 1
                    if any(path_hit(r["source_path"], q["expected"]) for r in rows_[:1]):
                        store_hits[name][1] += 1
                    store_hits[name][2] += 1

    conn.close()

    def stats(vals: list[float]) -> dict:
        return {
            "n": len(vals),
            "mean_ms": round(float(np.mean(vals)), 2),
            "p50_ms": round(_pct(vals, 50), 2),
            "p95_ms": round(_pct(vals, 95), 2),
            "max_ms": round(max(vals), 2),
        }

    report = {
        "chunks": len(chunks),
        "dim": metadata_dim,
        "model": meta.get("model_name"),
        "repeats": repeats,
        "sqlite_vec_fts5": {
            "build_seconds": round(sqlite_build_s, 2),
            "size_bytes": sqlite_size,
            "size_mb": round(sqlite_size / (1024 * 1024), 2),
            "dense_retrieval": stats(sqlite_dense_ms),
            "hybrid_retrieval": stats(sqlite_hybrid_ms),
            "top3_hit_rate": round(store_hits["sqlite"][0] / qcount, 4),
            "top1_hit_rate": round(store_hits["sqlite"][1] / qcount, 4),
        },
        "lancedb": {
            "rows": rows,
            "build_seconds": round(lance_build_s, 2),
            "size_bytes": lance_size,
            "size_mb": round(lance_size / (1024 * 1024), 2),
            "dense_retrieval": stats(lance_dense_ms),
            "hybrid_retrieval": stats(lance_hybrid_ms),
            "top3_hit_rate": round(store_hits["lancedb"][0] / qcount, 4),
            "top1_hit_rate": round(store_hits["lancedb"][1] / qcount, 4),
        },
        "notes": {
            "latency_scope": "retrieval only (precomputed query vector; excludes query embedding and cross-encoder rerank)",
            "sqlite_build": "schema + chunk/vector/FTS insert",
            "lancedb_build": "pyarrow table create + FTS index build",
        },
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--export-dir", default="/tmp/flowintel-store-bench")
    ap.add_argument("--out", default=None)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    config = load_config(args.config)
    out = Path(args.out) if args.out else (config.index_dir.parent / "reports" / "store_benchmark.json")
    rep = run_store_bench(config, Path(args.export_dir), out, args.repeats)
    print(json.dumps({k: v for k, v in rep.items() if k != "notes"}, indent=2))


if __name__ == "__main__":
    main()
