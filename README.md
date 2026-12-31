# FlowIntel

FlowIntel is a local, self-contained knowledge index for repositories and apps
that need to answer "how does this work?" with citations. It combines
structure-aware Markdown/AST chunking, local embedding models, hybrid
dense + BM25 retrieval with reciprocal-rank fusion, cross-encoder reranking, a
read-only MCP server, versioned refresh, and a golden-question regression gate.

The engine ships no project paths, corpus rules, registry content, golden
questions, or secrets. Each project supplies its own `flowintel.json` and its
own docs, specs, capability registry, and evaluation data.

## Alpha status

FlowIntel is **alpha**. It was extracted into this standalone repository on
2026-12-30 and has not been published to npm or PyPI (the placeholder packages
under `packages/` are prepared but unpublished). Config and output fields may
change before a stable release.

Measured results from the extraction report:

| Check | Result |
| --- | --- |
| Engine unit tests | 12 passed |
| Private 40-question golden gate | 39/40 top-3 (0.975 overall), gate pass |
| Search category before/after tuning | 0.500 (2/4) → 1.000 (4/4) |
| Features category | 15/16 (0.9375); one remaining miss |
| Other golden categories | 1.000 each |

These numbers come from a single private documentation/spec/code corpus and
are not a public benchmark. See `packages/README.md` for the unpublished
package placeholders and `LICENSE` for the current (proprietary placeholder)
licence notice; an open-source licence has not been chosen.

## What FlowIntel is excellent for

- Documentation- and spec-heavy products with Markdown docs, specs and ADRs.
- Apps that must explain how a feature works across docs, specs, registry
  entries and source code, with path/commit citations.
- Teams that want local, read-only retrieval over a repository (embeddings and
  reranking run locally; index data stays on disk).
- Agent workflows that need a capability registry check before claiming a
  feature does not exist.

## What a repo needs to make it excellent

1. **Markdown docs, specs and ADRs with headings** — chunking follows the
   heading tree and keeps section titles as context.
2. **A maintained capability registry or feature inventory** — a committed JSON
   list linking each feature to its description, spec, docs, code paths and
   screenshots. It is indexed as a boosted source and verified against paths.
3. **30–50 golden questions** — hand-written questions with expected paths and
   categories, used as a regression gate on every change.
4. **Git as the source of truth** — tracked files are indexed; `refresh` and
   `backstop` follow commits on the configured branch, and the index is
   switched atomically only after a successful build.
5. **Secrets excluded by construction** — indexing reads tracked files only
   and skips conventional secret names (`.env*`, keys, certificates, credential
   files). Never commit secrets in the first place; add project-specific
   exclusions to `corpus` rules if needed.

## Quickstart

Requires Python 3.11+. A virtual environment with the dependencies from
`pyproject.toml` is recommended.

```sh
python -m venv .venv
. .venv/bin/activate
pip install -e .
```

A neutral example project is included at `examples/site/` (Website Redesign,
Q1 Roadmap, Team Handbook, Launch Checklist) and wired to
`config/example.json`:

```sh
flowintel --config config/example.json rebuild
flowintel --config config/example.json status
flowintel --config config/example.json query "what are the Q1 roadmap priorities" --target all
flowintel --config config/example.json eval-gate --report reports/gate.json
```

Without installing the package, prefix the commands with
`PYTHONPATH=. python -m flowintel.cli`.

`rebuild` embeds the corpus and activates a new index version. `refresh` does a
hash-incremental update; `backstop` checks the configured branch and refreshes
when it moved. The first build downloads the embedding and reranker models
into `models_dir` unless they are already cached.

## Project config

Point the CLI at a JSON config file (or set `FLOWINTEL_CONFIG`). Relative paths
resolve from the config file's directory, and paths inside `registry` resolve
from the indexed repo. `--repo` / `--index-dir` and `FLOWINTEL_REPO` /
`FLOWINTEL_INDEX_DIR` override config paths.

Key fields (see `config/example.json`):

- `name`: project name used in MCP instructions and tool descriptions.
- `repo`, `branch`: checkout to index and the branch tracked for refresh.
- `index_dir`, `models_dir`: index versions and model cache location.
- `corpus`: `docs` (`files`, `prefixes`, `extensions`), `specs`
  (`prefixes`, `extensions`), `code` (list of `prefixes`, `extensions`,
  optional `exclude_contains`).
- `registry`: `path` to the capability registry JSON and optional
  `required_fields`.
- `golden_questions`, `negative_questions`, `thresholds`: evaluation input
  paths. Negative questions are absent-feature probes that must return a
  `not_found` verdict.
- `boost_weights`: per-source-type RRF multipliers, e.g. `{"capability": 1.35}`.
- `rerank_rrf_weight`: mix of cross-encoder score with normalized RRF score
  (`rerank + weight * rrf/max_rrf`); `0` uses pure rerank order.
- `stopwords`: extra BM25 stopwords for this project.
- `embedding`: model map, `default_model`, `reranker`, `rerank_candidates`,
  `rrf_k`.

## MCP tools

Run the read-only MCP server over stdio or Streamable HTTP:

```sh
flowintel --config config/example.json mcp --transport stdio
flowintel --config config/example.json mcp --transport http --host 127.0.0.1 --port 8766
```

Tools exposed:

- `search_capabilities` — search the capability registry (features, code paths,
  spec, doc links, screenshots).
- `search_docs` — hybrid search over docs, specs and capability entries with
  citations.
- `search_code` — hybrid search over AST-chunked source code with citations.

Every search response carries `verdict` (`found`, `weak` or `not_found`),
`action` (`answer`, `verify` or `abstain`), `best_rerank_score`,
`best_rrf_score`, `indexed_develop_sha`, `latency_ms`, `crag` metadata and
`guidance`. Search runs a CRAG-style (Corrective RAG) loop in the engine:

1. **Retrieve and grade** — hybrid dense + BM25/RRF retrieval and cross-encoder
   rerank; each returned chunk gets `grade` = `relevant`, `ambiguous` or
   `irrelevant` from its rerank score against the calibrated thresholds.
2. **Answer only from relevant chunks** — `verdict=found` (`action=answer`):
   cite the returned path/spec/commit and do not add claims outside
   `grade=relevant` results.
3. **One rewrite retry on weak** — when the best grade is `ambiguous`, the
   query is rewritten deterministically (question/filler stopwords stripped) and
   retrieved once more; `crag.rewritten_query`, `crag.retried`,
   `crag.retry_verdict` and `crag.retry_best_rerank_score` report what happened.
   If the retry is `found`, its results are returned with the original `query`.
4. **Abstain and escalate on not_found** — `verdict=not_found`
   (`action=abstain`): do not claim the feature exists or is missing from the
   index alone; escalate by searching the repository/code directly or launching
   an agent. If the item is then found in the repository, that is a
   documentation/registry gap: document it and add a golden question. A still
   `weak` result (`action=verify`) stays unconfirmed and must be verified in
   code or docs.

Nearest neighbours are still returned on `weak`/`not_found` for inspection, but
callers must follow the verdict. A `weak` result must never be used to claim a
feature exists or is missing; verify it in code or docs. MCP server
instructions, tool descriptions and response guidance carry the same protocol,
so any coding agent or MCP client gets guarded behaviour by default. Grading
uses the existing rerank scores (no extra model call, effectively zero added
latency); the retry adds one search pass only on `weak`. The engine ships no
LangChain/LangGraph dependency: CRAG is implemented directly over FlowIntel's
calibrated retrieval stack.

Each result carries a citation with path, spec (when known), heading/symbol
anchor and the indexed commit SHA. HTTP mode additionally serves `GET /health`
and `GET`/`POST /query`. A generic MCP client entry looks like:

```json
{
  "command": "flowintel",
  "args": ["--config", "/path/to/flowintel.json", "mcp", "--transport", "stdio"]
}
```

## Golden questions and eval gate

`golden_questions` is a JSON list of questions:

```json
[
  {
    "id": "roadmap-priorities",
    "category": "docs",
    "question": "What are the Q1 Roadmap priorities?",
    "expected": ["docs/q1-roadmap.md"]
  }
]
```

`negative_questions` is a JSON list of plausible-but-absent features that must
return `not_found` (each with `id`, `question` and optional `category`/`why`).

`thresholds` is a JSON object with `overall_top3`, optional per-category
minimums, and a `verdict` block used by search responses and the gate:

```json
{
  "overall_top3": 0.75,
  "categories": { "docs": 0.75 },
  "verdict": {
    "found_min_rerank": 0.0,
    "weak_min_rerank": -5.0,
    "negatives_not_found": 1.0
  }
}
```

Calibrate the verdict thresholds from your own corpus: measure the best
rerank and RRF distributions of golden positives and verified-absent negative
probes, then put the chosen cutoffs here rather than guessing. The verdict is
gated on the rerank score; when reranking is disabled, results are reported as
`weak` because RRF alone is not a calibrated confidence signal.

Run the gate:

```sh
flowintel --config config/example.json eval-gate --report reports/gate.json
```

`eval-gate` scores each positive question at top-3 by expected path, checks
each negative question expects a `not_found` verdict, enforces both directions
of the thresholds, writes the per-question report (including the CRAG
confusion matrix: correct answers, correct abstentions, false abstentions and
false answers), and exits non-zero on a failed threshold. Other helpers:

- `evaluate_crag(index, questions, negatives)` in `flowintel.eval` — run the
  full CRAG answer/abstain evaluation and return the confusion matrix,
  first-pass verdicts, retry recovery and latency summary.
- `benchmark-models` — compare configured embedding models on the same corpus
  and golden questions.
- `rerank_rrf_weight`, `boost_weights`, registry entries and golden expected
  paths are the main tuning knobs; tune on your own corpus and keep the gate
  green.

## Layout

| Path | Purpose |
| --- | --- |
| `flowintel/config.py` | Loads a project `flowintel.json`, resolves paths, env overrides and model/boost settings |
| `flowintel/chunker.py` | Markdown section chunks; tree-sitter AST chunks for TS/JS; tracked-file allowlist and secret exclusion |
| `flowintel/capabilities.py` | Loads and verifies a project capability registry JSON, builds boosted capability chunks |
| `flowintel/models.py` | FastEmbed ONNX embedders and sentence-transformers cross-encoder reranker |
| `flowintel/store_sqlite.py` | sqlite-vec + FTS5 store, RRF fusion, per-source-type boost weights, incremental delete/insert |
| `flowintel/store_lancedb.py` | LanceDB + native FTS comparison store |
| `flowintel/indexer.py` | Full build, hash-incremental refresh, branch backstop, atomic version symlink switch |
| `flowintel/query.py` | Read-only hybrid query layer with RRF + rerank blend, CRAG grading/rewrite retry, verdicts and citations |
| `flowintel/mcp_server.py` | Read-only MCP server (stdio and Streamable HTTP) plus `/health` and `/query` |
| `flowintel/eval.py` | Golden-question regression gate and embedding model benchmark |
| `flowintel/premade_eval.py` | Premade tool evaluation adapters (`--tool self-test`) |
| `flowintel/cli.py` | `flowintel` CLI: `rebuild`, `refresh`, `backstop`, `status`, `query`, `search-*`, `eval-gate`, `benchmark-models`, `mcp` |
| `config/example.json` | Generic project config pointing at the neutral example project |
| `examples/site/` | Neutral example corpus (Website Redesign, Q1 Roadmap, Team Handbook, Launch Checklist) |
| `packages/` | Placeholder npm and PyPI packages for `flowintel` and `flow-intel` (not published) |
| `tests/` | Engine tests |

## Development

```sh
pytest -q
python -m flowintel.premade_eval --tool self-test --out /tmp/flowintel-self-test.json
```

The engine tests cover Markdown/AST chunking, hybrid RRF/boost retrieval,
incremental refresh with atomic version switch, registry verification,
premade-eval scoring and the rerank/RRF blend. Run `eval-gate` against the
neutral example to smoke-test the gate end to end (a model download is
required on first run).
