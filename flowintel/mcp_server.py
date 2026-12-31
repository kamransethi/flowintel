"""Read-only MCP server exposing a FlowIntel knowledge index (stdio / HTTP)."""
from __future__ import annotations

import os
from pathlib import Path

from .config import ProjectConfig, load_config
from .query import KnowledgeIndex


def build_instructions(name: str) -> str:
    return (
        f"Read-only FlowIntel knowledge index for {name}. Before saying a {name} feature is missing, call "
        "search_capabilities and check the capability registry. Every search runs a CRAG-style loop in the "
        "server: retrieve (hybrid dense+BM25 RRF + cross-encoder rerank), grade each top chunk from its rerank "
        "score (relevant/ambiguous/irrelevant), on verdict=weak rewrite the query once and re-retrieve, and "
        "return verdict, action (answer/verify/abstain), best rerank/rrf scores, the indexed commit SHA, "
        "guidance and crag metadata; every result carries grade and a citation with path, spec and the indexed "
        "commit SHA. Direct-coding protocol: verdict=found means answer only from grade=relevant cited chunks "
        "(cite path/spec/commit). verdict=weak means do not assert an answer: treat it as unconfirmed, verify "
        "in code or docs, and never claim a feature exists or is missing from weak hits. verdict=not_found "
        "means abstain: the item is not in the index at this SHA, so do not claim the feature exists or is "
        "missing from this alone; escalate by searching the repository/code directly or launching an agent. If "
        "it is found in the repository, that is a documentation/registry gap: document it and add a golden "
        "question."
    )


def build_server(config: ProjectConfig, index_dir: Path | None = None):
    from mcp.server.mcpserver import MCPServer
    from mcp.types import ToolAnnotations

    read_only = ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    )
    index = KnowledgeIndex(config, index_dir, rerank=True)
    name = config.name
    instructions = build_instructions(name)
    server = MCPServer("flowintel", instructions=instructions)

    @server.tool(
        name="search_capabilities",
        description=(
            f"Search the {name} capability registry (features and tools: description, code paths, "
            "spec, doc link, screenshots). Check this before claiming a feature is missing. Returns a "
            "found/weak/not_found verdict, chunk grades, CRAG rewrite-retry metadata, guidance and best scores."
        ),
        annotations=read_only,
    )
    def search_capabilities(query: str, limit: int = 8) -> dict:
        return index.search_capabilities(query, limit=limit)

    @server.tool(
        name="search_docs",
        description=(
            f"Search {name} docs, specs and capability registry using hybrid dense+BM25 RRF and "
            "cross-encoder rerank. Returns a found/weak/not_found verdict, chunk grades, CRAG "
            "rewrite-retry metadata, guidance, snippets and path/spec/commit citations."
        ),
        annotations=read_only,
    )
    def search_docs(query: str, limit: int = 8) -> dict:
        return index.search_docs(query, limit=limit)

    @server.tool(
        name="search_code",
        description=(
            f"Search AST-chunked {name} source code using hybrid dense+BM25 RRF and cross-encoder "
            "rerank. Returns a found/weak/not_found verdict, chunk grades, CRAG rewrite-retry metadata, "
            "guidance, symbol/path snippets and path/commit citations."
        ),
        annotations=read_only,
    )
    def search_code(query: str, limit: int = 8) -> dict:
        return index.search_code(query, limit=limit)

    @server.custom_route("/health", methods=["GET"])
    async def health(_request):
        from starlette.responses import JSONResponse

        m = index.meta()
        return JSONResponse(
            {
                "status": "ok",
                "indexed_develop_sha": m.get("indexed_develop_sha"),
                "version": m.get("version"),
                "model": m.get("model_name"),
                "chunks": m.get("chunk_count"),
            }
        )

    @server.custom_route("/query", methods=["GET", "POST"])
    async def query_route(request):
        from starlette.responses import JSONResponse

        if request.method == "POST":
            try:
                body = await request.json()
            except Exception:
                body = {}
            q = str(body.get("query") or body.get("q") or "")
            target = str(body.get("target") or "docs")
            limit = int(body.get("limit") or 5)
            rerank = bool(body.get("rerank", True))
        else:
            q = request.query_params.get("query") or request.query_params.get("q") or ""
            target = request.query_params.get("target", "docs")
            limit = int(request.query_params.get("limit", "5"))
            rerank = request.query_params.get("rerank", "true").lower() != "false"
        if not q:
            return JSONResponse({"error": "missing query"}, status_code=400)
        if target not in ("capabilities", "docs", "code", "all"):
            return JSONResponse({"error": "bad target"}, status_code=400)
        return JSONResponse(index.search(q, target=target, limit=max(1, min(limit, 50)), rerank=rerank))

    return server


def run_server(
    config: ProjectConfig,
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 8766,
    index_dir: str | None = None,
):
    server = build_server(config, Path(index_dir) if index_dir else None)
    if transport == "http":
        server.run(transport="streamable-http", host=host, port=port, json_response=False)
    else:
        server.run(transport="stdio")


if __name__ == "__main__":
    cfg = load_config(os.environ.get("FLOWINTEL_CONFIG"))
    run_server(
        cfg,
        "http" if "--http" in os.sys.argv else "stdio",
        host=os.environ.get("FLOWINTEL_HOST", "127.0.0.1"),
        port=int(os.environ.get("FLOWINTEL_PORT", "8766")),
    )
