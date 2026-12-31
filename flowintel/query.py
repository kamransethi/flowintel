"""Read-only hybrid query layer with RRF fusion, rerank and citations."""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Callable

from .config import ProjectConfig
from .models import get_embedder, get_reranker
from .store_sqlite import get_meta, hybrid_search, open_db

TARGETS = {
    "capabilities": ["capability"],
    "docs": ["capability", "doc", "spec"],
    "code": ["code"],
    "all": None,
}

DEFAULT_VERDICT_THRESHOLDS = {
    "found_min_rerank": 0.0,
    "weak_min_rerank": -5.0,
}

VERDICT_GUIDANCE = {
    "found": (
        "Relevant evidence found in the index at this SHA. Answer only from results with grade=relevant and "
        "cite the returned path, spec and commit before answering."
    ),
    "weak": (
        "Weak match only after one query-rewrite retry: do not assert an answer. Treat as unconfirmed and "
        "verify in code or docs before answering. Never claim a feature exists or is missing from weak hits."
    ),
    "not_found": (
        "Not found in the index at this SHA. Abstain from answering: do not claim the feature exists or is missing "
        "from this alone; escalate: search the repository/code directly or launch an agent. If found in the "
        "repository, that is a documentation/registry gap: document it and add a golden question."
    ),
}

ACTION_BY_VERDICT = {"found": "answer", "weak": "verify", "not_found": "abstain"}

REWRITE_STOPWORDS = frozenset(
    """a an the and or but if then else of in on at to for from by with without into onto over under about as
    is are was were be been being am do does did doing have has had having can could should would will shall
    may might must i me my we our you your it its this that these those there here what which who whom whose
    when where why how between them difference differ work""".split()
)


def classify_verdict(
    best_rerank: float | None,
    best_rrf: float | None,
    thresholds: dict[str, float] | None = None,
) -> str:
    """Classify retrieval confidence from the best scores using configured thresholds."""
    t = {**DEFAULT_VERDICT_THRESHOLDS, **(thresholds or {})}
    if best_rerank is None:
        # RRF-only results overlap positives and negatives; treat them as unconfirmed.
        return "weak" if best_rrf is not None else "not_found"
    if best_rerank >= t["found_min_rerank"]:
        return "found"
    if best_rerank >= t["weak_min_rerank"]:
        return "weak"
    return "not_found"


def rewrite_query(query: str) -> str:
    """Deterministic CRAG rewrite: drop question/filler stopwords and keep content tokens."""
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9_.\-/]*", query)
    kept = [t for t in tokens if t.lower() not in REWRITE_STOPWORDS]
    rewritten = " ".join(kept).strip()
    return rewritten if rewritten and rewritten.lower() != query.strip().lower() else query.strip()


def grade_chunk(rerank_score: float | None, thresholds: dict[str, float] | None = None) -> str:
    """Grade one retrieved chunk from its cross-encoder score."""
    t = {**DEFAULT_VERDICT_THRESHOLDS, **(thresholds or {})}
    if rerank_score is None:
        return "ambiguous"
    if rerank_score >= t["found_min_rerank"]:
        return "relevant"
    if rerank_score >= t["weak_min_rerank"]:
        return "ambiguous"
    return "irrelevant"


class KnowledgeIndex:
    def __init__(self, config: ProjectConfig, index_dir: Path | None = None, rerank: bool = True):
        self.config = config
        self.index_dir = Path(index_dir or config.index_dir)
        self.rerank_enabled = rerank
        self._lock = threading.Lock()
        self._version = None
        self._conn = None
        self._meta = None
        self._capabilities: dict[str, dict] = {}
        self._embedder = None
        self._reload()

    def _reload(self) -> None:
        current = self.index_dir / "current"
        if not current.exists():
            raise RuntimeError(f"No index at {current}")
        vdir = current.resolve()
        if vdir == self._version:
            return
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
        db = vdir / "index.sqlite"
        conn = open_db(db, readonly=True)
        meta = get_meta(conn)
        cap_path = vdir / "capabilities.json"
        caps = {}
        if cap_path.exists():
            for c in json.loads(cap_path.read_text(encoding="utf-8")):
                caps[c["id"]] = c
        self._version = vdir
        self._conn = conn
        self._meta = meta
        self._capabilities = caps
        self._embedder = None

    def _ensure_fresh(self) -> None:
        current = self.index_dir / "current"
        if current.exists() and current.resolve() != self._version:
            with self._lock:
                self._reload()

    def meta(self) -> dict:
        self._ensure_fresh()
        return self._meta

    def _embedder_obj(self):
        if self._embedder is None:
            self._embedder = get_embedder(self.config, self._meta["model_key"])
        return self._embedder

    def _format_result(self, row: dict, commit: str) -> dict:
        spec = row.get("spec")
        if not spec and row.get("source_type") == "spec":
            spec = row.get("source_path")
        citation = {
            "path": row["source_path"],
            "spec": spec,
            "commit": commit,
            "anchor": row.get("anchor") or "",
            "symbol": row.get("symbol") or "",
            "heading": row.get("heading") or "",
            "source_type": row["source_type"],
        }
        score = row.get("_score", row.get("_rerank", row.get("_rrf")))
        out = {
            "source_type": row["source_type"],
            "title": row.get("title") or "",
            "heading": row.get("heading") or "",
            "symbol": row.get("symbol") or "",
            "path": row["source_path"],
            "spec": spec,
            "commit": commit,
            "snippet": row["content"][:1200],
            "content": row["content"][:2000],
            "score": score,
            "rrf_score": row.get("_rrf"),
            "dense_rank": row.get("_dense_rank"),
            "bm25_rank": row.get("_bm25_rank"),
            "rerank_score": row.get("_rerank"),
            "citation": citation,
        }
        if row.get("capability_id"):
            cap = self._capabilities.get(row["capability_id"], {})
            out.update(
                {
                    "capability_id": row["capability_id"],
                    "feature": cap.get("feature", row.get("title")),
                    "description": cap.get("description", row["content"]),
                    "kind": cap.get("kind"),
                    "code_paths": cap.get("code_paths", []),
                    "spec": cap.get("spec", spec),
                    "related_specs": cap.get("related_specs", []),
                    "doc_links": cap.get("doc_links", []),
                    "screenshots": cap.get("screenshots", []),
                }
            )
            out["citation"]["spec"] = cap.get("spec", spec)
        return out

    def _search_once(
        self,
        query: str,
        target: str,
        limit: int,
        mode: str,
        do_rerank: bool,
        candidate_limit: int | None,
    ) -> dict:
        self._ensure_fresh()
        if target not in TARGETS:
            raise ValueError(f"Unknown target {target}; use {list(TARGETS)}")
        types = TARGETS[target]
        embedder = self._embedder_obj()
        qvec = embedder.embed_query(query)
        cand_n = candidate_limit or max(self.config.rerank_candidates, limit * 4)
        with self._lock:
            if self._conn is None:
                self._reload()
            candidates = hybrid_search(
                self._conn,
                query,
                qvec,
                types=types,
                limit=cand_n,
                boost_weights=self.config.boost_weights,
                rrf_k=self.config.rrf_k,
                stopwords=self.config.stopwords,
            )
        meta = self._meta
        commit = meta["indexed_develop_sha"]
        if do_rerank and candidates:
            reranker = get_reranker(self.config)
            scores = reranker.score(query, [c["content"] for c in candidates])
            for c, s in zip(candidates, scores):
                c["_rerank"] = s
            weight = self.config.rerank_rrf_weight
            max_rrf = max((c.get("_rrf") or 0.0) for c in candidates) or 1.0
            for c in candidates:
                c["_score"] = c["_rerank"] + weight * ((c.get("_rrf") or 0.0) / max_rrf)
            candidates = sorted(candidates, key=lambda c: c["_score"], reverse=True)
        results = [self._format_result(c, commit) for c in candidates[:limit]]
        thresholds = self.config.verdict_thresholds
        for r in results:
            r["grade"] = grade_chunk(r.get("rerank_score"), thresholds)
        rerank_scores = [r["rerank_score"] for r in results if r.get("rerank_score") is not None]
        rrf_scores = [r["rrf_score"] for r in results if r.get("rrf_score") is not None]
        best_rerank = max(rerank_scores) if rerank_scores else None
        best_rrf = max(rrf_scores) if rrf_scores else None
        verdict = classify_verdict(best_rerank, best_rrf, thresholds)
        return {
            "query": query,
            "target": target,
            "mode": mode if mode == "dense" else "hybrid+rrf" + ("+rerank" if do_rerank else ""),
            "verdict": verdict,
            "best_rerank_score": best_rerank,
            "best_rrf_score": best_rrf,
            "guidance": VERDICT_GUIDANCE[verdict],
            "indexed_develop_sha": commit,
            "indexed_branch": meta.get("indexed_branch"),
            "indexed_at": meta.get("indexed_at"),
            "index_version": meta.get("version"),
            "model": meta.get("model_name"),
            "index": {
                "store": meta.get("store"),
                "chunk_count": meta.get("chunk_count"),
                "file_count": meta.get("file_count"),
            },
            "results": results,
        }

    def search(
        self,
        query: str,
        target: str = "docs",
        limit: int = 5,
        mode: str = "hybrid",
        rerank: bool | None = None,
        candidate_limit: int | None = None,
        crag: bool = True,
        rewriter: Callable[[str], str] | None = None,
    ) -> dict:
        """Hybrid search with CRAG grading and one rewrite retry on a weak verdict."""
        started = time.perf_counter()
        do_rerank = self.rerank_enabled if rerank is None else rerank
        first = self._search_once(query, target, limit, mode, do_rerank, candidate_limit)
        chosen = first
        rewritten = None
        retried = False
        retry = None
        if crag and do_rerank and first["verdict"] == "weak":
            candidate_query = (rewriter or rewrite_query)(query)
            if candidate_query and candidate_query.strip().lower() != query.strip().lower():
                rewritten = candidate_query
                retried = True
                retry = self._search_once(candidate_query, target, limit, mode, do_rerank, candidate_limit)
                if retry["verdict"] == "found":
                    chosen = retry
        out = dict(chosen)
        out["query"] = query
        out["action"] = ACTION_BY_VERDICT[out["verdict"]]
        out["crag"] = {
            "enabled": bool(crag),
            "grading": "cross_encoder_rerank" if do_rerank else "none",
            "initial_verdict": first["verdict"],
            "initial_best_rerank_score": first["best_rerank_score"],
            "rewritten_query": rewritten,
            "retried": retried,
            "retry_verdict": retry["verdict"] if retry else None,
            "retry_best_rerank_score": retry["best_rerank_score"] if retry else None,
            "relevant_results": sum(1 for r in out["results"] if r.get("grade") == "relevant"),
        }
        out["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        return out

    def search_capabilities(self, query: str, limit: int = 5) -> dict:
        return self.search(query, target="capabilities", limit=limit)

    def search_docs(self, query: str, limit: int = 5) -> dict:
        return self.search(query, target="docs", limit=limit)

    def search_code(self, query: str, limit: int = 5) -> dict:
        return self.search(query, target="code", limit=limit)
