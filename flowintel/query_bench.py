"""End-to-end query latency (embed, hybrid retrieval, cross-encoder rerank)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .config import ProjectConfig, load_config
from .eval import load_questions, path_hit
from .models import get_reranker
from .query import TARGETS, KnowledgeIndex
from .store_sqlite import hybrid_search


def _pct(vals: list[float], p: float) -> float:
    arr = sorted(vals)
    idx = min(len(arr) - 1, max(0, int(round((p / 100.0) * (len(arr) - 1)))))
    return arr[idx]


def _stats(vals: list[float]) -> dict:
    return {
        "n": len(vals),
        "mean_ms": round(float(np.mean(vals)), 1),
        "p50_ms": round(float(_pct(vals, 50)), 1),
        "p95_ms": round(float(_pct(vals, 95)), 1),
        "max_ms": round(float(max(vals)), 1),
    }


def run_query_bench(config: ProjectConfig, index_dir: Path | None = None, out_path: Path | None = None) -> dict:
    index = KnowledgeIndex(config, index_dir, rerank=True)
    questions = load_questions(config)
    embedder = index._embedder_obj()
    reranker = get_reranker(config)
    targets = TARGETS["all"]
    for q in questions[:3]:
        index.search(q["question"], target="all", limit=3, rerank=True)
    totals, embeds, retrievals, reranks = [], [], [], []
    hits = 0
    for q in questions:
        t0 = time.perf_counter()
        qvec = embedder.embed_query(q["question"])
        t1 = time.perf_counter()
        candidates = hybrid_search(
            index._conn,
            q["question"],
            qvec,
            types=targets,
            limit=config.rerank_candidates,
            boost_weights=config.boost_weights,
            rrf_k=config.rrf_k,
            stopwords=config.stopwords,
        )
        t2 = time.perf_counter()
        scores = reranker.score(q["question"], [c["content"] for c in candidates]) if candidates else []
        if candidates:
            max_rrf = max((c.get("_rrf") or 0.0) for c in candidates) or 1.0
            final = [
                s + config.rerank_rrf_weight * ((c.get("_rrf") or 0.0) / max_rrf)
                for c, s in zip(candidates, scores)
            ]
            order = sorted(range(len(candidates)), key=lambda i: final[i], reverse=True)[:3]
        else:
            order = []
        results = [candidates[i] for i in order]
        t3 = time.perf_counter()
        embeds.append((t1 - t0) * 1000)
        retrievals.append((t2 - t1) * 1000)
        reranks.append((t3 - t2) * 1000)
        totals.append((t3 - t0) * 1000)
        if any(path_hit(r["source_path"], q["expected"]) for r in results):
            hits += 1
    report = {
        "indexed_develop_sha": index.meta().get("indexed_develop_sha"),
        "index_version": index.meta().get("version"),
        "model": index.meta().get("model_name"),
        "chunks": index.meta().get("chunk_count"),
        "questions": len(questions),
        "top3_hit_rate": round(hits / len(questions), 4),
        "end_to_end": _stats(totals),
        "embed_query": _stats(embeds),
        "hybrid_retrieval": _stats(retrievals),
        "rerank_24_candidates": _stats(reranks),
        "cold_start_note": "model + reranker loaded before warmup; observed cold model load is excluded",
    }
    out_path = out_path or (config.index_dir.parent / "reports" / "query_latency.json")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--index-dir", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    config = load_config(args.config, index_dir=args.index_dir)
    print(json.dumps(run_query_bench(config, Path(args.index_dir) if args.index_dir else None, Path(args.out) if args.out else None), indent=2))


if __name__ == "__main__":
    main()
