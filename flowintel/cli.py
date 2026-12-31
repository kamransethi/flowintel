"""FlowIntel CLI: build/refresh/query/eval/MCP entry points."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_config
from .indexer import backstop_check, full_build, incremental_refresh
from .query import KnowledgeIndex
from .store_sqlite import get_meta, open_db


def _print_json(obj) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def _index_summary(index_dir: Path) -> dict:
    cur = index_dir / "current"
    if not cur.exists():
        return {"exists": False, "index_dir": str(index_dir)}
    vdir = cur.resolve()
    conn = open_db(vdir / "index.sqlite", readonly=True)
    try:
        meta = get_meta(conn)
    finally:
        conn.close()
    meta.pop("files", None)
    size = sum(p.stat().st_size for p in vdir.iterdir() if p.is_file())
    return {
        "exists": True,
        "current": str(vdir),
        "version_dir_bytes": size,
        "version_dir_mb": round(size / (1024 * 1024), 2),
        "versions": sorted(p.name for p in (index_dir / "versions").glob("*")),
        "meta": meta,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="flowintel", description="FlowIntel knowledge index")
    parser.add_argument("--config", default=None)
    parser.add_argument("--repo", default=None)
    parser.add_argument("--index-dir", default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("rebuild", help="Full rebuild into a new atomic index version")
    p.add_argument("--model", default=None)
    p.add_argument("--trigger", default="manual")

    p = sub.add_parser("refresh", help="Hash-incremental refresh into a new atomic version")
    p.add_argument("--model", default=None)
    p.add_argument("--trigger", default="manual")

    p = sub.add_parser("backstop", help="Check the project branch and refresh if it moved")
    p.add_argument("--no-fetch", action="store_true")
    p.add_argument("--no-pull", action="store_true")

    sub.add_parser("status", help="Show current index metadata and size")

    p = sub.add_parser("query", help="Query the local index")
    p.add_argument("query")
    p.add_argument("--target", default="docs", choices=["capabilities", "docs", "code", "all"])
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--no-rerank", action="store_true")
    p.add_argument("--json", action="store_true")

    for name, target in (("search-capabilities", "capabilities"), ("search-docs", "docs"), ("search-code", "code")):
        p = sub.add_parser(name, help=f"Query {target}")
        p.add_argument("query")
        p.add_argument("--limit", type=int, default=5)
        p.add_argument("--json", action="store_true")

    p = sub.add_parser("eval-gate", help="Golden-question regression gate")
    p.add_argument("--report", default=None)
    p.add_argument("--target", default="all", choices=["capabilities", "docs", "code", "all"])
    p.add_argument("--no-rerank", action="store_true")

    p = sub.add_parser("benchmark-models", help="Benchmark embedding models on golden questions")
    p.add_argument("--models", nargs="*", default=None)
    p.add_argument("--out", default=None)

    p = sub.add_parser("mcp", help="Run read-only MCP server")
    p.add_argument("--transport", default="stdio", choices=["stdio", "http"])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8766)

    p = sub.add_parser("export-store-bench", help="Internal: export chunks/vectors from sqlite index")
    p.add_argument("--out-dir", default="/tmp/flowintel-store-bench")

    args = parser.parse_args(argv)
    config = load_config(args.config, repo=args.repo, index_dir=args.index_dir)
    index_dir = config.index_dir

    if args.cmd == "rebuild":
        model = args.model or config.default_model
        if model not in config.embedding_models:
            parser.error(f"unknown model {model!r}; choices: {sorted(config.embedding_models)}")
        meta = full_build(config, model, trigger=args.trigger)
        _print_json(meta)
        return 0
    if args.cmd == "refresh":
        if args.model and args.model not in config.embedding_models:
            parser.error(f"unknown model {args.model!r}; choices: {sorted(config.embedding_models)}")
        meta = incremental_refresh(config, model_key=args.model, trigger=args.trigger)
        _print_json(meta)
        return 0
    if args.cmd == "backstop":
        res = backstop_check(config, trigger="backstop", pull=not args.no_pull, fetch=not args.no_fetch)
        _print_json(res)
        return 0
    if args.cmd == "status":
        _print_json(_index_summary(index_dir))
        return 0
    if args.cmd in ("query", "search-capabilities", "search-docs", "search-code"):
        target = {
            "search-capabilities": "capabilities",
            "search-docs": "docs",
            "search-code": "code",
        }.get(args.cmd, getattr(args, "target", "docs"))
        rerank = not getattr(args, "no_rerank", False)
        idx = KnowledgeIndex(config, rerank=rerank)
        res = idx.search(args.query, target=target, limit=args.limit, rerank=rerank)
        if getattr(args, "json", False):
            _print_json(res)
        else:
            print(
                f"verdict: {res['verdict']}  action: {res['action']}  "
                f"best_rerank: {res['best_rerank_score']}  best_rrf: {res['best_rrf_score']}  "
                f"indexed_develop_sha: {res['indexed_develop_sha']}  version: {res['index_version']}  "
                f"model: {res['model']}  latency_ms: {res['latency_ms']}"
            )
            crag = res["crag"]
            if crag["retried"]:
                print(
                    f"crag: retried once with rewritten query: {crag['rewritten_query']!r}  "
                    f"(initial verdict {crag['initial_verdict']}, retry verdict {crag['retry_verdict']})"
                )
            print(res["guidance"])
            for i, r in enumerate(res["results"], 1):
                print(
                    f"{i}. [{r['source_type']}] grade={r.get('grade')} {r.get('title') or r['path']} "
                    f"({r['score']:.3f})"
                )
                if r.get("feature") and r.get("feature") != r.get("title"):
                    print(f"   feature: {r['feature']}")
                print(f"   path: {r['path']}  spec: {r['spec']}  commit: {r['commit']}")
                print(f"   {r['snippet'][:240].replace(chr(10), ' ')}")
        return 0
    if args.cmd == "eval-gate":
        from .eval import run_gate

        idx = KnowledgeIndex(config, rerank=not args.no_rerank)
        ok, res = run_gate(idx, Path(args.report) if args.report else None)
        _print_json({k: v for k, v in res.items() if k != "per_question"})
        if not ok:
            print("FAILED:", "; ".join(res["gate_failures"]), file=sys.stderr)
            return 1
        return 0
    if args.cmd == "benchmark-models":
        from .eval import benchmark_models

        rep = benchmark_models(config, args.models, out_path=Path(args.out) if args.out else None)
        print(json.dumps({k: v["top3_hit_rate"] for k, v in rep["models"].items()}, indent=2))
        return 0
    if args.cmd == "mcp":
        from .mcp_server import run_server

        run_server(config, args.transport, args.host, args.port, str(index_dir))
        return 0
    if args.cmd == "export-store-bench":
        from .store_sqlite import export_chunks_and_vectors

        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        cur = index_dir / "current"
        chunks, vecs, dim = export_chunks_and_vectors(cur.resolve() / "index.sqlite")
        import numpy as np

        np.save(out / "vectors.npy", vecs)
        (out / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
        meta = _index_summary(index_dir)["meta"]
        (out / "meta.json").write_text(json.dumps({**meta, "dim": dim}, indent=2), encoding="utf-8")
        print(f"exported {len(chunks)} chunks dim {dim} to {out}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
