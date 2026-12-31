"""Project configuration for the FlowIntel knowledge index engine.

The engine ships no project paths, corpus rules, registry location, golden
questions or boost weights. Each project supplies a JSON config file.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

DEFAULT_EMBEDDING_MODELS = {
    "qwen3-0.6b": "Qwen/Qwen3-Embedding-0.6B",
    "jina-code-v2": "jinaai/jina-embeddings-v2-base-code",
    "embeddinggemma-300m": "google/embeddinggemma-300m",
}
DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_RERANK_CANDIDATES = 24
DEFAULT_RRF_K = 60
DEFAULT_RERANK_RRF_WEIGHT = 3.0
DEFAULT_REQUIRED_FIELDS = (
    "id",
    "kind",
    "feature",
    "description",
    "code_paths",
    "spec",
    "doc_links",
    "screenshots",
)
DEFAULT_BOOST_WEIGHTS = {"capability": 1.35}

MAX_CHUNK_CHARS = 1600
MIN_CHUNK_CHARS = 40
MAX_FILE_BYTES = 500_000


@dataclass
class ProjectConfig:
    path: Path
    name: str
    repo: Path
    branch: str
    index_dir: Path
    models_dir: Path
    corpus: dict[str, Any] = field(default_factory=dict)
    registry_path: Path | None = None
    registry_required_fields: tuple[str, ...] = DEFAULT_REQUIRED_FIELDS
    golden_questions: Path | None = None
    negative_questions: Path | None = None
    thresholds: Path | None = None
    verdict_thresholds: dict[str, float] = field(default_factory=dict)
    bench_dir: Path | None = None
    boost_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_BOOST_WEIGHTS))
    stopwords: tuple[str, ...] = ()
    rerank_rrf_weight: float = DEFAULT_RERANK_RRF_WEIGHT
    embedding_models: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_EMBEDDING_MODELS))
    default_model: str = "embeddinggemma-300m"
    reranker_model: str = DEFAULT_RERANK_MODEL
    rerank_candidates: int = DEFAULT_RERANK_CANDIDATES
    rrf_k: int = DEFAULT_RRF_K

    @property
    def project_dir(self) -> Path:
        return self.path.parent

    def with_overrides(self, repo: str | Path | None = None, index_dir: str | Path | None = None) -> "ProjectConfig":
        return replace(
            self,
            repo=Path(repo).resolve() if repo else self.repo,
            index_dir=Path(index_dir).resolve() if index_dir else self.index_dir,
        )


def load_config(
    path: str | Path | None = None,
    repo: str | Path | None = None,
    index_dir: str | Path | None = None,
) -> ProjectConfig:
    """Load a project config. Relative paths resolve from the config file's directory."""
    config_path = Path(path or os.environ.get("FLOWINTEL_CONFIG") or "flowintel.json").resolve()
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    base = config_path.parent

    def resolve(value: str | None, default: str | None = None) -> Path | None:
        if value is None:
            value = default
        if value is None:
            return None
        p = Path(value).expanduser()
        return p if p.is_absolute() else (base / p).resolve()

    repo_path = Path(repo or os.environ.get("FLOWINTEL_REPO") or resolve(raw.get("repo"), ".")).resolve()
    index_path = Path(
        index_dir or os.environ.get("FLOWINTEL_INDEX_DIR") or resolve(raw.get("index_dir"), "index")
    ).resolve()
    models_dir = resolve(raw.get("models_dir"), "models/hf")
    assert models_dir is not None

    registry_raw = raw.get("registry")

    def resolve_registry(value: str | None) -> Path | None:
        if value is None:
            return None
        p = Path(value).expanduser()
        return p if p.is_absolute() else (repo_path / p).resolve()

    if isinstance(registry_raw, dict):
        registry_path = resolve_registry(registry_raw.get("path"))
        required = tuple(registry_raw.get("required_fields") or DEFAULT_REQUIRED_FIELDS)
    elif isinstance(registry_raw, str):
        registry_path = resolve_registry(registry_raw)
        required = DEFAULT_REQUIRED_FIELDS
    else:
        registry_path = None
        required = DEFAULT_REQUIRED_FIELDS

    embedding = raw.get("embedding") or {}
    models = {**DEFAULT_EMBEDDING_MODELS, **{str(k): str(v) for k, v in (embedding.get("models") or {}).items()}}
    default_model = str(embedding.get("default_model") or raw.get("model") or "embeddinggemma-300m")
    if default_model not in models:
        raise ValueError(f"default model {default_model!r} not in embedding.models {sorted(models)}")

    golden = resolve(raw.get("golden_questions"))
    negative = resolve(raw.get("negative_questions"))
    thresholds = resolve(raw.get("thresholds"))
    verdict_thresholds = {}
    if thresholds and thresholds.exists():
        verdict_thresholds = {
            str(k): float(v) for k, v in (json.loads(thresholds.read_text(encoding="utf-8")).get("verdict") or {}).items()
            if isinstance(v, (int, float))
        }
    bench_dir = resolve(raw.get("bench_dir"), "models/bench")
    boost_weights = {
        str(k): float(v) for k, v in (raw.get("boost_weights") or DEFAULT_BOOST_WEIGHTS).items()
    }

    os.environ.setdefault("HF_HOME", str(models_dir))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    return ProjectConfig(
        path=config_path,
        name=str(raw.get("name") or config_path.stem),
        repo=repo_path,
        branch=str(raw.get("branch") or "develop"),
        index_dir=index_path,
        models_dir=models_dir,
        corpus=dict(raw.get("corpus") or {}),
        registry_path=registry_path,
        registry_required_fields=required,
        golden_questions=golden,
        negative_questions=negative,
        thresholds=thresholds,
        verdict_thresholds=verdict_thresholds,
        bench_dir=bench_dir,
        boost_weights=boost_weights,
        stopwords=tuple(str(w).lower() for w in (raw.get("stopwords") or [])),
        rerank_rrf_weight=float(raw.get("rerank_rrf_weight", DEFAULT_RERANK_RRF_WEIGHT)),
        embedding_models=models,
        default_model=default_model,
        reranker_model=str(embedding.get("reranker") or DEFAULT_RERANK_MODEL),
        rerank_candidates=int(embedding.get("rerank_candidates") or DEFAULT_RERANK_CANDIDATES),
        rrf_k=int(embedding.get("rrf_k") or DEFAULT_RRF_K),
    )
