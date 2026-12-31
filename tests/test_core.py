import hashlib
import json
import os
import shutil
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

from flowintel import indexer, query as query_module
from flowintel.capabilities import build_capabilities, load_registry, verify_capabilities
from flowintel.chunker import chunk_code, chunk_markdown
from flowintel.config import load_config
from flowintel.eval import evaluate_crag
from flowintel.premade_eval import evaluate_search
from flowintel.query import VERDICT_GUIDANCE, classify_verdict, grade_chunk, rewrite_query
from flowintel.store_sqlite import add_chunks, create_schema, hybrid_search, open_db, rrf_fuse


class FakeEmbedder:
    key = "fake"
    model_name = "fake"
    dim = 8

    def embed_passages(self, texts, batch_size=16, progress=False):
        out = []
        for t in texts:
            h = hashlib.sha256(t.encode()).digest()
            v = np.frombuffer(h[: self.dim], dtype=np.uint8).astype(np.float32) + 0.1
            out.append(v / np.linalg.norm(v))
        return np.vstack(out)

    def embed_passages_cached(self, texts, cache_path=None, progress=False):
        return self.embed_passages(texts, progress=progress)

    def embed_query(self, q):
        return self.embed_passages([q])[0]


class RankedEmbedder(FakeEmbedder):
    dim = 2

    def embed_passages(self, texts, batch_size=16, progress=False):
        out = []
        for t in texts:
            out.append([1.0, 0.0] if "alpha" in t.lower() else [0.0, 1.0])
        return np.asarray(out, dtype=np.float32)

    def embed_query(self, q):
        return np.asarray([1.0, 0.0], dtype=np.float32)


class FakeReranker:
    def score(self, query, texts):
        return [5.0 if "alpha" not in t.lower() else 0.0 for t in texts]


def make_config(tmp_path: Path, **overrides):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "README.md").write_text("# Demo\n\n## Alpha\n\nAlpha body text long enough.\n", encoding="utf-8")
    (repo / "docs").mkdir()
    (repo / "docs" / "beta.md").write_text("# Beta\n\nBeta body text long enough.\n", encoding="utf-8")
    (repo / "specs" / "001-demo").mkdir(parents=True)
    (repo / "specs" / "001-demo" / "spec.md").write_text(
        "# Feature Specification: demo\n\n## Understanding\n\n- **Goal**: Demo feature.\n", encoding="utf-8"
    )
    (repo / "src").mkdir()
    (repo / "src" / "demo.ts").write_text(
        "export function demo(): string { return 'beta'; }\n", encoding="utf-8"
    )
    registry = repo / "registry.json"
    registry.write_text(
        json.dumps(
            [
                {
                    "id": "spec:001-demo",
                    "kind": "feature",
                    "feature": "demo",
                    "description": "Demo feature.",
                    "code_paths": ["src/demo.ts"],
                    "spec": "specs/001-demo/spec.md",
                    "doc_links": ["README.md"],
                    "screenshots": [],
                    "keywords": ["demo"],
                }
            ]
        ),
        encoding="utf-8",
    )
    cfg = {
        "name": "Demo",
        "repo": str(repo),
        "branch": "develop",
        "index_dir": str(tmp_path / "index"),
        "models_dir": str(tmp_path / "models" / "hf"),
        "corpus": {
            "docs": {"files": ["README.md"], "prefixes": ["docs/"], "extensions": [".md"]},
            "specs": {"prefixes": ["specs/"], "extensions": [".md"]},
            "code": [{"prefixes": ["src/"], "extensions": [".ts"], "exclude_contains": ["/__tests__/"]}],
        },
        "registry": {"path": "registry.json"},
        "golden_questions": "questions.json",
        "thresholds": "thresholds.json",
        "boost_weights": {"capability": 1.35},
        "stopwords": ["demo"],
    }
    cfg.update(overrides)
    path = tmp_path / "flowintel.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return load_config(path), repo, tmp_path / "index"


def test_markdown_headings_and_fences():
    md = (
        "# Title\n\n## Alpha\n\nAlpha body text long enough.\n\n```md\n# not a heading\n```\n\n"
        "## Beta\n\nBeta body text long enough."
    )
    chunks = chunk_markdown("docs/demo.md", md, "doc")
    headings = [c["heading"] for c in chunks]
    assert "Title > Alpha" in headings and "Title > Beta" in headings
    assert not any("not a heading" in h for h in headings)
    assert any("# not a heading" in c["content"] for c in chunks)


def test_ast_code_chunking_symbols():
    code = '''export interface Page { index: number }
export function splitPages(md: string): Page[] {
  return md.split("\\\\newpage").map((p, index) => ({ index }));
}
export class Comments {
  list(): string[] { return ["a"]; }
  add(x: string): void { console.log(x); }
}
'''
    chunks = chunk_code("src/demo.ts", code)
    text = " ".join(c["symbol"] for c in chunks)
    assert "splitPages" in text
    assert "Comments" in text
    assert all(c["source_type"] == "code" for c in chunks)


def test_sqlite_hybrid_rrf_and_fts_and_boost():
    conn = open_db(Path(":memory:"), readonly=False)
    create_schema(conn, 2)
    chunks = [
        {"chunk_id": "c1", "file_key": "a.md", "source_path": "a.md", "source_type": "doc", "title": "Page", "heading": "Page", "symbol": "", "anchor": "a", "spec": None, "content": "page pagination newpage breaks", "content_hash": "1", "capability_id": None},
        {"chunk_id": "c2", "file_key": "b.md", "source_path": "b.md", "source_type": "capability", "title": "Comments", "heading": "cap", "symbol": "cap", "anchor": "b", "spec": "spec.md", "content": "review comments markdown", "content_hash": "2", "capability_id": "spec:x"},
        {"chunk_id": "c3", "file_key": "c.ts", "source_path": "c.ts", "source_type": "code", "title": "render", "heading": "", "symbol": "render", "anchor": "L1", "spec": None, "content": "function render() { return 'page'; }", "content_hash": "3", "capability_id": None},
    ]
    vecs = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32)
    add_chunks(conn, chunks, vecs)
    conn.commit()
    res = hybrid_search(conn, "review comments", np.array([0.9, 0.1], dtype=np.float32), types=["capability", "doc"], limit=2)
    assert res and res[0]["chunk_id"] == "c2"
    code = hybrid_search(conn, "page pagination", np.array([1.0, 0.0], dtype=np.float32), types=["code"], limit=2)
    assert code and code[0]["source_type"] == "code"
    boosted = rrf_fuse([{"chunk_id": "d", "source_type": "doc"}, {"chunk_id": "c", "source_type": "capability"}], [], boost_weights={"capability": 2.0})
    assert boosted[0]["chunk_id"] == "c"
    conn.close()


def test_premade_eval_scores_against_golden_paths():
    qs = [{"id": "a", "category": "cat", "question": "q", "expected": ["src/a.ts"]}]
    report = evaluate_search("fake", "search", lambda _q: ["src/a.ts", "docs/b.md"], Path("/repo"), questions=qs)
    assert report["top3_hit_rate"] == 1.0
    assert report["per_question"][0]["top3"][0]["path"] == "src/a.ts"


def test_registry_load_verify_and_capability_chunks(tmp_path):
    config, repo, _ = make_config(tmp_path)
    registry = load_registry(config, repo)
    assert len(registry) == 1
    assert verify_capabilities(registry, repo) == []
    caps = build_capabilities(config, repo)
    assert caps[0]["search_text"].startswith("Feature: demo")
    (repo / "src" / "demo.ts").unlink()
    assert "missing path src/demo.ts" in verify_capabilities(registry, repo)[0]


def test_incremental_refresh_versions_and_atomic_switch(tmp_path):
    config, repo, idx = make_config(tmp_path)
    import subprocess

    subprocess.run(["git", "init", "-q", "-b", "develop"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@example.invalid", "-c", "user.name=t", "commit", "-qm", "init"],
        cwd=repo,
        check=True,
    )
    with mock.patch.object(indexer, "get_embedder", return_value=FakeEmbedder()):
        m1 = indexer.full_build(config, "fake-embedder", trigger="test")
        assert m1["indexed_develop_sha"]
        v1 = (idx / "current").resolve()
        noop = indexer.incremental_refresh(config, trigger="test")
        assert noop.get("noop") is True
        (repo / "README.md").write_text("# Demo\n\n## Alpha\n\nChanged incremental marker.\n", encoding="utf-8")
        subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
        subprocess.run(
            ["git", "-c", "user.email=t@example.invalid", "-c", "user.name=t", "commit", "-qm", "change"],
            cwd=repo,
            check=True,
        )
        m2 = indexer.incremental_refresh(config, trigger="test")
        assert "README.md" in m2["changed_files"]
        assert m2["chunk_count"] <= m1["chunk_count"]
        v2 = (idx / "current").resolve()
        assert v2 != v1 and v2.exists() and v1.exists()
        assert m2["indexed_develop_sha"] != m1["indexed_develop_sha"]


def test_rerank_rrf_blend_controls_order(tmp_path):
    config, repo, idx = make_config(tmp_path)
    import subprocess

    subprocess.run(["git", "init", "-q", "-b", "develop"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@example.invalid", "-c", "user.name=t", "commit", "-qm", "init"],
        cwd=repo,
        check=True,
    )
    with mock.patch.object(indexer, "get_embedder", return_value=RankedEmbedder()):
        indexer.full_build(config, "fake-embedder", trigger="test")
    with mock.patch.object(query_module, "get_embedder", return_value=RankedEmbedder()), mock.patch.object(
        query_module, "get_reranker", return_value=FakeReranker()
    ):
        no_blend = query_module.KnowledgeIndex(replace(config, rerank_rrf_weight=0.0))
        blended = query_module.KnowledgeIndex(replace(config, rerank_rrf_weight=100.0))
        assert no_blend.search("alpha", target="docs", limit=2)["results"][0]["path"] != "README.md"
        assert blended.search("alpha", target="docs", limit=2)["results"][0]["path"] == "README.md"


class KeywordReranker:
    def score(self, query, texts):
        words = [w for w in query.lower().split() if len(w) > 3]
        return [5.0 if any(w in t.lower() for w in words) else -6.0 for t in texts]


def test_verdict_classification_thresholds():
    thresholds = {"found_min_rerank": 1.0, "weak_min_rerank": -3.0}
    assert classify_verdict(1.0, 0.02, thresholds) == "found"
    assert classify_verdict(0.99, 0.02, thresholds) == "weak"
    assert classify_verdict(-3.0, 0.02, thresholds) == "weak"
    assert classify_verdict(-3.01, 0.02, thresholds) == "not_found"
    assert classify_verdict(None, 0.04, thresholds) == "weak"
    assert classify_verdict(None, None, thresholds) == "not_found"
    assert "escalate" in VERDICT_GUIDANCE["not_found"]
    assert "unconfirmed" in VERDICT_GUIDANCE["weak"]
    assert "exists or is missing from weak hits" in VERDICT_GUIDANCE["weak"]


def test_mcp_instructions_cover_full_crag_protocol():
    from flowintel.mcp_server import build_instructions

    text = build_instructions("Demo").lower()
    for term in (
        "grade each top chunk",
        "answer only from grade=relevant",
        "rewrite the query once",
        "never claim a feature exists or is missing from weak hits",
        "abstain",
        "escalate",
        "not_found",
    ):
        assert term in text, term


def test_search_response_verdict_and_gate_both_directions(tmp_path):
    import subprocess

    config, repo, idx = make_config(tmp_path, negative_questions="negative_questions.json")
    (tmp_path / "questions.json").write_text(
        json.dumps([{"id": "pos-beta", "category": "docs", "question": "Where is beta?", "expected": ["docs/beta.md"]}]),
        encoding="utf-8",
    )
    (tmp_path / "negative_questions.json").write_text(
        json.dumps([{"id": "neg-gamma", "category": "negative", "question": "Where is gamma?"}]),
        encoding="utf-8",
    )
    (tmp_path / "thresholds.json").write_text(
        json.dumps(
            {
                "overall_top3": 1.0,
                "categories": {"docs": 1.0},
                "verdict": {"found_min_rerank": 1.0, "weak_min_rerank": -3.0, "negatives_not_found": 1.0},
            }
        ),
        encoding="utf-8",
    )
    config = load_config(tmp_path / "flowintel.json")
    subprocess.run(["git", "init", "-q", "-b", "develop"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@example.invalid", "-c", "user.name=t", "commit", "-qm", "init"],
        cwd=repo,
        check=True,
    )
    with mock.patch.object(indexer, "get_embedder", return_value=FakeEmbedder()):
        indexer.full_build(config, "fake-embedder", trigger="test")
    with mock.patch.object(query_module, "get_embedder", return_value=FakeEmbedder()), mock.patch.object(
        query_module, "get_reranker", return_value=KeywordReranker()
    ):
        ki = query_module.KnowledgeIndex(config)
        found = ki.search("beta", target="docs", limit=3)
        assert found["verdict"] == "found"
        assert found["best_rerank_score"] >= 1.0 and found["best_rrf_score"] is not None
        assert found["indexed_develop_sha"] and "cite" in found["guidance"].lower()
        missing = ki.search("gamma", target="docs", limit=3)
        assert missing["verdict"] == "not_found"
        assert missing["best_rerank_score"] <= -3.0
        assert "escalate" in missing["guidance"]
        from flowintel.eval import run_gate

        ok, report = run_gate(ki)
        assert ok, report["gate_failures"]
        assert report["top3_hit_rate"] == 1.0
        assert report["negatives_not_found_rate"] == 1.0
        assert report["negatives"][0]["verdict"] == "not_found"


class RewriteAwareReranker:
    def score(self, query, texts):
        q = query.lower()
        if "beta" not in q:
            return [-6.0 for _ in texts]
        has_scaffold = any(w in q.split() for w in ("how", "do", "does", "i"))
        score = 0.0 if has_scaffold else 5.0
        return [score if "beta" in t.lower() else -6.0 for t in texts]


def test_rewrite_query_and_grade_chunk_thresholds():
    assert rewrite_query("How do I search workspace images into a note?") == "search workspace images note"
    assert rewrite_query("How do I do it?") == "How do I do it?"
    thresholds = {"found_min_rerank": 1.0, "weak_min_rerank": -3.0}
    assert grade_chunk(1.0, thresholds) == "relevant"
    assert grade_chunk(0.99, thresholds) == "ambiguous"
    assert grade_chunk(-3.0, thresholds) == "ambiguous"
    assert grade_chunk(-3.01, thresholds) == "irrelevant"
    assert grade_chunk(None, thresholds) == "ambiguous"


def test_crag_one_rewrite_retry_on_weak_and_no_retry_elsewhere(tmp_path):
    import subprocess

    config, repo, idx = make_config(tmp_path)
    (tmp_path / "questions.json").write_text(
        json.dumps([{"id": "pos-beta", "category": "docs", "question": "find beta", "expected": ["docs/beta.md"]}]),
        encoding="utf-8",
    )
    (tmp_path / "thresholds.json").write_text(
        json.dumps({"overall_top3": 1.0, "categories": {"docs": 1.0},
                    "verdict": {"found_min_rerank": 1.0, "weak_min_rerank": -3.0, "negatives_not_found": 1.0}}),
        encoding="utf-8",
    )
    config = load_config(tmp_path / "flowintel.json")
    subprocess.run(["git", "init", "-q", "-b", "develop"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@example.invalid", "-c", "user.name=t", "commit", "-qm", "init"],
        cwd=repo,
        check=True,
    )
    with mock.patch.object(indexer, "get_embedder", return_value=FakeEmbedder()):
        indexer.full_build(config, "fake-embedder", trigger="test")
    calls = []

    def rewriter(q):
        calls.append(q)
        return rewrite_query(q)

    with mock.patch.object(query_module, "get_embedder", return_value=FakeEmbedder()), mock.patch.object(
        query_module, "get_reranker", return_value=RewriteAwareReranker()
    ):
        ki = query_module.KnowledgeIndex(config)
        weak = ki.search("How do I find beta?", target="docs", limit=3, rewriter=rewriter)
        assert weak["verdict"] == "found" and weak["action"] == "answer"
        assert weak["crag"]["initial_verdict"] == "weak" and weak["crag"]["retried"] is True
        assert weak["crag"]["rewritten_query"] == "find beta"
        assert weak["crag"]["retry_verdict"] == "found"
        assert weak["results"][0]["grade"] == "relevant"
        assert len(calls) == 1
        calls.clear()
        found = ki.search("beta", target="docs", limit=3, rewriter=rewriter)
        assert found["verdict"] == "found" and found["crag"]["retried"] is False and calls == []
        missing = ki.search("gamma zeta", target="docs", limit=3, rewriter=rewriter)
        assert missing["verdict"] == "not_found" and missing["action"] == "abstain"
        assert missing["crag"]["retried"] is False and calls == []
        no_crag = ki.search("How do I find beta?", target="docs", limit=3, crag=False, rewriter=rewriter)
        assert no_crag["verdict"] == "weak" and no_crag["crag"]["retried"] is False and calls == []


def test_evaluate_crag_confusion_matrix_both_directions(tmp_path):
    import subprocess

    config, repo, idx = make_config(tmp_path, negative_questions="negative_questions.json")
    (tmp_path / "questions.json").write_text(
        json.dumps([{"id": "pos-beta", "category": "docs", "question": "beta", "expected": ["docs/beta.md"]}]),
        encoding="utf-8",
    )
    (tmp_path / "negative_questions.json").write_text(
        json.dumps([{"id": "neg-gamma", "category": "negative", "question": "gamma"}]),
        encoding="utf-8",
    )
    (tmp_path / "thresholds.json").write_text(
        json.dumps({"overall_top3": 1.0, "categories": {"docs": 1.0},
                    "verdict": {"found_min_rerank": 1.0, "weak_min_rerank": -3.0, "negatives_not_found": 1.0}}),
        encoding="utf-8",
    )
    config = load_config(tmp_path / "flowintel.json")
    subprocess.run(["git", "init", "-q", "-b", "develop"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@example.invalid", "-c", "user.name=t", "commit", "-qm", "init"],
        cwd=repo,
        check=True,
    )
    with mock.patch.object(indexer, "get_embedder", return_value=FakeEmbedder()):
        indexer.full_build(config, "fake-embedder", trigger="test")
    with mock.patch.object(query_module, "get_embedder", return_value=FakeEmbedder()), mock.patch.object(
        query_module, "get_reranker", return_value=KeywordReranker()
    ):
        ki = query_module.KnowledgeIndex(config)
        crag = evaluate_crag(ki)
        assert crag["confusion"] == {
            "correct_answers": 1,
            "false_abstentions": 0,
            "correct_abstentions": 1,
            "false_answers": 0,
        }
        assert crag["latency_ms"]["n"] == 2
        assert crag["positives_top3_hit"] == 1
