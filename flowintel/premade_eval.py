"""Evaluate premade graph/semantic tools on the project's golden questions.

Each adapter returns up to three repo-relative paths per question; scoring shares
`path_hit` and `_category_stats` with the custom index benchmark.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

from .config import load_config
from .eval import _category_stats, load_questions, path_hit


def _rel(path: str, repo: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(repo.resolve()))
    except Exception:
        return path


def evaluate_search(tool: str, search_tool: str, search, repo: Path, questions, top_k: int = 3) -> dict:
    per_q = []
    t0 = time.time()
    for q in questions:
        st = time.time()
        hits = [{"path": _rel(p, repo)} for p in search(q["question"])[:top_k]]
        per_q.append(
            {
                "id": q["id"],
                "category": q["category"],
                "question": q["question"],
                "top3_hit": any(path_hit(h["path"], q["expected"]) for h in hits),
                "top3": hits,
                "seconds": round(time.time() - st, 2),
            }
        )
    overall = round(sum(1 for r in per_q if r["top3_hit"]) / len(per_q), 4)
    return {
        "tool": tool,
        "search_tool": search_tool,
        "top_k": top_k,
        "questions": len(per_q),
        "top3_hit_rate": overall,
        "categories": _category_stats(per_q),
        "seconds": round(time.time() - t0, 2),
        "per_question": per_q,
    }


def codebase_synapse_search(binary: str, data_dir: str, project: str, home: str, env=None):
    env = dict(env or os.environ, HOME=home, XDG_CACHE_HOME=home + "/.cache")

    def search(query: str) -> list[str]:
        args = json.dumps({"project": project, "query": query, "limit": 3})
        p = subprocess.run(
            [binary, "-d", data_dir, "--log-level", "error", "--run-tool", "semantic_search", "--tool-args", args],
            capture_output=True, text=True, env=env, check=True,
        )
        return [r["node"]["file_path"] for r in json.loads(p.stdout)[:3]]

    return search


def vecgrep_search(python: str, src_dir: str, repo: str, home: str, env=None):
    env = dict(env or os.environ, HOME=home, XDG_CACHE_HOME=home + "/.cache", PYTHONPATH=src_dir)
    code = (
        "import json,sys\n"
        "from vecgrep.server import search_code\n"
        "txt=search_code(sys.argv[1], sys.argv[2], top_k=3, min_score=0.0)\n"
        "import re\n"
        "paths=[]\n"
        "for line in txt.splitlines():\n"
        " m=re.match(r'^\\[(\\d+)\\] (.+?):\\d+-\\d+ \\(score: [0-9.]+\\)$', line.strip())\n"
        " if m: paths.append(m.group(2))\n"
        "print(json.dumps(paths[:3]))\n"
    )
    def search(query: str) -> list[str]:
        p = subprocess.run([python, "-c", code, query, repo], capture_output=True, text=True, env=env, check=True)
        return json.loads(p.stdout.splitlines()[-1])[:3]

    return search


class _McpStdio:
    def __init__(self, cmd: list[str], env: dict, cwd: str):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1, env=env, cwd=cwd)
        self.i = 0
        self._call("initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "premade-eval", "version": "1"}})
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}) + "\n")
        self.p.stdin.flush()

    def _call(self, method: str, params: dict) -> dict:
        self.i += 1
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.i, "method": method, "params": params}) + "\n")
        self.p.stdin.flush()
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("MCP server exited")
            line = line.strip()
            if line.startswith("{"):
                try:
                    o = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if o.get("id") == self.i:
                    return o

    def tool(self, name: str, arguments: dict) -> dict:
        r = self._call("tools/call", {"name": name, "arguments": arguments})
        return json.loads(r["result"]["content"][0]["text"])

    def close(self):
        self.p.terminate()


def code_graph_rag_session(node: str, server_js: str, repo: str, db_path: str, home: str, env=None):
    env = dict(env or os.environ, HOME=home, DATABASE_PATH=db_path, MCP_DEBUG_DISABLE_SEMANTIC="0", MCP_AGENT_TIMEOUT="600000")
    return _McpStdio([node, server_js, repo], env, str(Path(server_js).resolve().parent.parent))


def treeweft_search(base_url: str, path_prefix: str):
    def search(query: str) -> list[str]:
        req = urllib.request.Request(
            base_url.rstrip("/") + "/search",
            data=json.dumps({"query": query, "top_k": 3, "path_prefix": path_prefix}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
        return [c["file_path"] for c in data.get("chunks", [])[:3]]

    return search


def self_test() -> None:
    qs = [{"id": "a", "category": "cat", "question": "q", "expected": ["src/a.ts"]}]

    def fake(_q):
        return ["src/a.ts", "docs/b.md"]

    r = evaluate_search("fake", "search", fake, Path("/repo"), questions=qs)
    assert r["top3_hit_rate"] == 1.0 and r["categories"]["cat"]["top3_hit_rate"] == 1.0
    assert r["per_question"][0]["top3"][0]["path"] == "src/a.ts"
    print("self-test ok")


def main() -> None:
    ap = argparse.ArgumentParser(description="Premade tool evaluation on golden questions")
    ap.add_argument("--tool", required=True, choices=["codebase-synapse", "vecgrep", "code-graph-rag", "treeweft", "self-test"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--repo", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--binary", default="codebase-synapse")
    ap.add_argument("--data-dir", default="~/.codebase-synapse")
    ap.add_argument("--project", default="project")
    ap.add_argument("--home", default=str(Path.home()))
    ap.add_argument("--python", default="python3")
    ap.add_argument("--src-dir", default="")
    ap.add_argument("--node", default="node")
    ap.add_argument("--server-js", default="")
    ap.add_argument("--db-path", default="./.code-graph-rag/vectors.db")
    ap.add_argument("--base-url", default="http://127.0.0.1:8001")
    ap.add_argument("--path-prefix", default="")
    args = ap.parse_args()
    if args.tool == "self-test":
        self_test()
        return
    config = load_config(args.config, repo=args.repo)
    questions = load_questions(config)
    repo = Path(config.repo).resolve()
    ms = None
    try:
        if args.tool == "codebase-synapse":
            search = codebase_synapse_search(args.binary, args.data_dir, args.project, args.home)
            report = evaluate_search("codebase-synapse", "semantic_search", search, repo, questions)
        elif args.tool == "vecgrep":
            search = vecgrep_search(args.python, args.src_dir, str(repo), args.home)
            report = evaluate_search("vecgrep", "search_code", search, repo, questions)
        elif args.tool == "code-graph-rag":
            ms = code_graph_rag_session(args.node, args.server_js, str(repo), args.db_path, args.home)
            search = lambda q: [
                (it.get("metadata") or {}).get("path", "") for it in ms.tool("semantic_search", {"query": q, "limit": 3}).get("results", [])[:3]
            ]
            report = evaluate_search("code-graph-rag-mcp", "semantic_search", search, repo, questions)
        else:
            search = treeweft_search(args.base_url, args.path_prefix or str(repo))
            report = evaluate_search("treeweft", "search_code", search, repo, questions)
    finally:
        if ms:
            ms.close()
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{report['tool']}: top-3 {report['top3_hit_rate']:.1%} ({report['questions']} questions)")


if __name__ == "__main__":
    main()
