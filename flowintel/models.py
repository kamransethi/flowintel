"""Embedding (FastEmbed ONNX) and cross-encoder rerank backends."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from .config import ProjectConfig

_EMBEDDERS: dict[tuple[str, str], "Embedder"] = {}
_RERANKERS: dict[tuple[str, str], "Reranker"] = {}


def model_key_for_name(name: str, models: dict[str, str]) -> str:
    for k, v in models.items():
        if v == name:
            return k
    return name


class Embedder:
    def __init__(self, config: ProjectConfig, key_or_name: str):
        try:
            from fastembed import TextEmbedding
        except Exception as e:  # pragma: no cover
            raise RuntimeError("fastembed not installed") from e
        models = config.embedding_models
        self.models_dir = Path(config.models_dir)
        self.key = key_or_name if key_or_name in models else model_key_for_name(key_or_name, models)
        self.model_name = models.get(self.key, key_or_name)
        os.environ.setdefault("HF_HOME", str(self.models_dir))
        self.model = TextEmbedding(
            model_name=self.model_name,
            cache_dir=str(self.models_dir.parent / "fastembed"),
        )
        self.dim = int(self.model.embedding_size)

    def embed_queries(self, queries: list[str]) -> np.ndarray:
        vecs = [np.asarray(v, dtype=np.float32) for v in self.model.query_embed(queries)]
        arr = np.vstack(vecs)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.maximum(norms, 1e-12)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_queries([query])[0]

    def embed_passages(self, texts: list[str], batch_size: int = 16, progress: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        # Similar-length batches reduce padding waste on CPU ONNX.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        batch: list[str] = []
        batch_idx: list[int] = []

        def flush():
            nonlocal batch, batch_idx
            if not batch:
                return
            vecs = list(self.model.passage_embed(batch, batch_size=len(batch)))
            for idx, v in zip(batch_idx, vecs):
                out[idx] = v
            batch, batch_idx = [], []

        done = 0
        for idx in order:
            batch.append(texts[idx])
            batch_idx.append(idx)
            if len(batch) >= batch_size:
                flush()
                done += len(batch)
                if progress and done % (batch_size * 20) == 0:
                    print(f"  embedded {done}/{len(texts)}", file=sys.stderr, flush=True)
        flush()
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-12)

    def embed_passages_cached(
        self, texts: list[str], cache_path: Path | None = None, progress: bool = False
    ) -> np.ndarray:
        """Embed passages with a persistent content-hash cache (resumable builds)."""
        import hashlib
        import sqlite3
        import time

        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        cache_path = cache_path or (self.models_dir.parent / "embed_cache.sqlite")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(cache_path), timeout=60)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS cache (model TEXT, content_hash TEXT, dim INTEGER, vector BLOB, PRIMARY KEY(model, content_hash))"
        )
        hashes = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        missing: list[int] = []
        t0 = time.time()
        for i, h in enumerate(hashes):
            row = conn.execute(
                "SELECT vector FROM cache WHERE model=? AND content_hash=?", (self.model_name, h)
            ).fetchone()
            if row is not None and len(row[0]) == self.dim * 4:
                out[i] = np.frombuffer(row[0], dtype="<f4").astype(np.float32)
            else:
                missing.append(i)
        if missing:
            if progress:
                print(f"  embedding {len(missing)}/{len(texts)} uncached passages", file=sys.stderr, flush=True)
            # Embed missing in similar-length batches, keep cache writes in one transaction.
            order = sorted(missing, key=lambda i: len(texts[i]))
            batch: list[str] = []
            batch_idx: list[int] = []

            def flush():
                nonlocal batch, batch_idx
                if not batch:
                    return
                vecs = list(self.model.passage_embed(batch, batch_size=len(batch)))
                for idx, v in zip(batch_idx, vecs):
                    v = np.asarray(v, dtype=np.float32)
                    n = np.linalg.norm(v)
                    if n > 0:
                        v = v / n
                    out[idx] = v
                    conn.execute(
                        "INSERT OR REPLACE INTO cache(model, content_hash, dim, vector) VALUES(?,?,?,?)",
                        (self.model_name, hashes[idx], self.dim, v.astype("<f4").tobytes()),
                    )
                batch, batch_idx = [], []

            done = 0
            batches = 0
            for idx in order:
                batch.append(texts[idx])
                batch_idx.append(idx)
                if len(batch) >= 16:
                    flush()
                    batches += 1
                    done += 16
                    if batches % 10 == 0:
                        conn.commit()
                    if progress and done % 320 < 16:
                        print(f"  embedded {done}/{len(missing)}", file=sys.stderr, flush=True)
            flush()
            conn.commit()
            if progress:
                print(f"  embedded {len(missing)} missing passages in {time.time()-t0:.1f}s", file=sys.stderr, flush=True)
        conn.close()
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-12)


class Reranker:
    def __init__(self, name: str, models_dir: Path | None = None):
        from sentence_transformers import CrossEncoder

        if models_dir is not None:
            os.environ.setdefault("HF_HOME", str(models_dir))
        self.name = name
        self.model = CrossEncoder(name, device="cpu")

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        pairs = [(query, t[:1600]) for t in texts]
        scores = self.model.predict(pairs, batch_size=16, show_progress_bar=False)
        return [float(s) for s in np.asarray(scores).reshape(-1)]


def get_embedder(config: ProjectConfig, key_or_name: str) -> Embedder:
    key = key_or_name if key_or_name in config.embedding_models else model_key_for_name(key_or_name, config.embedding_models)
    cache_key = (key, str(config.models_dir))
    if cache_key not in _EMBEDDERS:
        _EMBEDDERS[cache_key] = Embedder(config, key)
    return _EMBEDDERS[cache_key]


def get_reranker(config: ProjectConfig) -> Reranker:
    cache_key = (config.reranker_model, str(config.models_dir))
    if cache_key not in _RERANKERS:
        _RERANKERS[cache_key] = Reranker(config.reranker_model, config.models_dir)
    return _RERANKERS[cache_key]
