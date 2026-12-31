"""Read-only hybrid query layer with RRF fusion, rerank and citations."""
from __future__ import annotations

import json
import threading
from pathlib import Path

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
    "found": "Relevant evidence found in the index at this SHA. Cite the returned path, spec and commit before answering.",
    "weak": "Weak match only: treat this as unconfirmed and verify in code or docs before answering.",
    "not_found": (
        "Not found in the index at this SHA. Do not claim the feature exists or is missing from this alone; "
        "escalate: search the repository/code directly or launch an agent. If found in the repository, that is a "
        "documentation/registry gap: document it and add a golden question."
    ),
}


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

    def search(
        self,
        query: str,
        target: str = "docs",
        limit: int = 5,
        mode: str = "hybrid",
        rerank: bool | None = None,
        candidate_limit: int | None = None,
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
        do_rerank = self.rerank_enabled if rerank is None else rerank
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
        rerank_scores = [r["rerank_score"] for r in results if r.get("rerank_score") is not None]
        rrf_scores = [r["rrf_score"] for r in results if r.get("rrf_score") is not None]
        best_rerank = max(rerank_scores) if rerank_scores else None
        best_rrf = max(rrf_scores) if rrf_scores else None
        verdict = classify_verdict(best_rerank, best_rrf, self.config.verdict_thresholds)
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

    def search_capabilities(self, query: str, limit: int = 5) -> dict:
        return self.search(query, target="capabilities", limit=limit)

    def search_docs(self, query: str, limit: int = 5) -> dict:
        return self.search(query, target="docs", limit=limit)

    def search_code(self, query: str, limit: int = 5) -> dict:
        return self.search(query, target="code", limit=limit)
