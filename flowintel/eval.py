"""Golden-question evaluation: model benchmark and regression gate."""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .capabilities import build_capabilities, capability_chunks
from .chunker import chunk_markdown, indexed_files
from .config import ProjectConfig
from .models import get_embedder


def load_questions(config: ProjectConfig) -> list[dict]:
    if config.golden_questions is None:
        return []
    return json.loads(Path(config.golden_questions).read_text(encoding="utf-8"))


def load_negative_questions(config: ProjectConfig) -> list[dict]:
    if config.negative_questions is None or not Path(config.negative_questions).exists():
        return []
    return json.loads(Path(config.negative_questions).read_text(encoding="utf-8"))


def path_hit(source_path: str, expected: list[str]) -> bool:
    for exp in expected:
        exp = exp.rstrip("/")
        if source_path == exp or source_path.startswith(exp + "/"):
            return True
    return False


def benchmark_corpus(config: ProjectConfig, repo: Path | None = None) -> list[dict]:
    """Capabilities + docs + every spec.md (feature-level knowledge corpus)."""
    repo = Path(repo or config.repo)
    caps = capability_chunks(build_capabilities(config, repo))
    chunks = list(caps)
    for rel, source_type in indexed_files(repo, config.corpus):
        if source_type == "doc":
            pass
        elif source_type == "spec" and rel.endswith("/spec.md"):
            pass
        else:
            continue
        text = (repo / rel).read_text(encoding="utf-8", errors="replace")
        chunks.extend(chunk_markdown(rel, text, source_type))
    return chunks


def _category_stats(per_q: list[dict]) -> dict:
    by_cat = defaultdict(list)
    for r in per_q:
        by_cat[r["category"]].append(1.0 if r["top3_hit"] else 0.0)
    return {
        cat: {"questions": len(vals), "top3_hit_rate": round(sum(vals) / len(vals), 4)}
        for cat, vals in sorted(by_cat.items())
    }


def benchmark_models(
    config: ProjectConfig,
    model_keys: list[str] | None = None,
    repo: Path | None = None,
    out_path: Path | None = None,
) -> dict:
    model_keys = model_keys or list(config.embedding_models)
    questions = load_questions(config)
    bench_dir = Path(config.bench_dir or (config.index_dir.parent / "models" / "bench"))
    bench_dir.mkdir(parents=True, exist_ok=True)
    repo = Path(repo or config.repo)
    corpus = benchmark_corpus(config, repo)
    texts = [c["content"] for c in corpus]
    expected_paths = [c["source_path"] for c in corpus]
    print(f"[bench] corpus chunks={len(corpus)} questions={len(questions)}", flush=True)
    out_path = out_path or (config.index_dir.parent / "reports" / "model_benchmark.json")
    report = {
        "corpus": {
            "chunks": len(corpus),
            "scope": "capabilities + docs + specs/**/spec.md",
            "questions": len(questions),
        },
        "models": {},
    }
    for key in model_keys:
        if key not in config.embedding_models:
            raise ValueError(f"Unknown model key {key}")
        emb = get_embedder(config, key)
        vec_path = bench_dir / f"{key}.npy"
        meta_path = bench_dir / f"{key}.meta.json"
        t0 = time.time()
        if vec_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if meta.get("chunks") == len(corpus) and meta.get("model") == emb.model_name:
                vectors = np.load(vec_path)
                print(f"[bench] reusing cached embeddings {key} {vectors.shape}", flush=True)
            else:
                vectors = emb.embed_passages(texts, progress=True)
                np.save(vec_path, vectors)
                meta_path.write_text(json.dumps({"chunks": len(corpus), "model": emb.model_name, "dim": emb.dim}))
        else:
            print(f"[bench] embedding {key} ({emb.model_name}, {emb.dim}d) ...", flush=True)
            vectors = emb.embed_passages(texts, progress=True)
            np.save(vec_path, vectors)
            meta_path.write_text(json.dumps({"chunks": len(corpus), "model": emb.model_name, "dim": emb.dim}))
        embed_s = round(time.time() - t0, 1)
        qvecs = emb.embed_queries([q["question"] for q in questions])
        sims = qvecs @ vectors.T
        top_idx = np.argsort(-sims, axis=1)[:, :3]
        per_q = []
        for qi, q in enumerate(questions):
            hits = []
            hit = False
            for idx in top_idx[qi]:
                p = expected_paths[int(idx)]
                hits.append({"path": p, "score": round(float(sims[qi, int(idx)]), 4)})
                if path_hit(p, q["expected"]):
                    hit = True
            per_q.append(
                {
                    "id": q["id"],
                    "category": q["category"],
                    "question": q["question"],
                    "top3_hit": hit,
                    "top3": hits,
                }
            )
        overall = round(sum(1 for r in per_q if r["top3_hit"]) / len(per_q), 4)
        report["models"][key] = {
            "model": emb.model_name,
            "dim": emb.dim,
            "backend": "fastembed ONNX (CPU)",
            "embed_seconds": embed_s,
            "top3_hit_rate": overall,
            "categories": _category_stats(per_q),
            "per_question": per_q,
        }
        print(
            f"[bench] {key}: top3={overall:.3f} "
            f"({sum(1 for r in per_q if r['top3_hit'])}/{len(per_q)}) embed={embed_s}s",
            flush=True,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def evaluate_index(index, questions: list[dict] | None = None, top_k: int = 3, target: str = "all") -> dict:
    questions = questions if questions is not None else load_questions(index.config)
    per_q = []
    t0 = time.time()
    for q in questions:
        res = index.search(q["question"], target=target, limit=top_k, rerank=True)
        hits = []
        hit = False
        for r in res["results"]:
            p = r["path"]
            hits.append(
                {
                    "path": p,
                    "source_type": r["source_type"],
                    "title": r.get("title"),
                    "score": r.get("score"),
                }
            )
            if path_hit(p, q["expected"]):
                hit = True
        per_q.append(
            {
                "id": q["id"],
                "category": q["category"],
                "question": q["question"],
                "top3_hit": hit,
                "top3": hits,
            }
        )
    overall = round(sum(1 for r in per_q if r["top3_hit"]) / len(per_q), 4)
    return {
        "indexed_develop_sha": index.meta().get("indexed_develop_sha"),
        "index_version": index.meta().get("version"),
        "model": index.meta().get("model_name"),
        "target": target,
        "top_k": top_k,
        "questions": len(per_q),
        "top3_hit_rate": overall,
        "categories": _category_stats(per_q),
        "seconds": round(time.time() - t0, 2),
        "per_question": per_q,
    }


def evaluate_negatives(index, questions: list[dict] | None = None, top_k: int = 3, target: str = "all") -> dict:
    questions = questions if questions is not None else load_negative_questions(index.config)
    if not questions:
        return {"questions": 0, "not_found_rate": None, "per_question": []}
    per_q = []
    for q in questions:
        res = index.search(q["question"], target=target, limit=top_k, rerank=True)
        per_q.append(
            {
                "id": q["id"],
                "category": q.get("category", "negative"),
                "question": q["question"],
                "verdict": res["verdict"],
                "not_found": res["verdict"] == "not_found",
                "best_rerank_score": res["best_rerank_score"],
                "best_rrf_score": res["best_rrf_score"],
                "top": [
                    {"path": r["path"], "score": r.get("score"), "rerank_score": r.get("rerank_score")}
                    for r in res["results"]
                ],
            }
        )
    rate = round(sum(1 for r in per_q if r["not_found"]) / len(per_q), 4)
    return {"questions": len(per_q), "not_found_rate": rate, "per_question": per_q}


def run_gate(index, report_path: Path | None = None) -> tuple[bool, dict]:
    config = index.config
    questions = load_questions(config)
    res = evaluate_index(index, questions, top_k=3)
    thresholds = {}
    if config.thresholds and Path(config.thresholds).exists():
        thresholds = json.loads(Path(config.thresholds).read_text())
    overall_min = float(thresholds.get("overall_top3", 0.85))
    failures = []
    if res["top3_hit_rate"] < overall_min:
        failures.append(f"overall {res['top3_hit_rate']} < {overall_min}")
    for cat, cat_min in thresholds.get("categories", {}).items():
        got = res["categories"].get(cat, {}).get("top3_hit_rate", 0.0)
        if got < float(cat_min):
            failures.append(f"{cat} {got} < {cat_min}")
    neg_thresholds = thresholds.get("verdict", {})
    neg_res = evaluate_negatives(index)
    if neg_res["questions"]:
        neg_min = float(neg_thresholds.get("negatives_not_found", 1.0))
        if neg_res["not_found_rate"] < neg_min:
            failures.append(f"negatives not_found {neg_res['not_found_rate']} < {neg_min}")
    res["negative_questions"] = neg_res["questions"]
    res["negatives_not_found_rate"] = neg_res["not_found_rate"]
    res["negatives"] = neg_res["per_question"]
    res["thresholds"] = thresholds
    res["gate_pass"] = not failures
    res["gate_failures"] = failures
    if report_path:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return not failures, res
