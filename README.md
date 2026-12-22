

https://github.com/user-attachments/assets/caa56b0f-3fc1-4aa2-86bb-1b1c8bfc2464

# EvidenceFlow AI

[![Python 3.13+](https://img.shields.io/badge/python-3.13+-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-orange.svg)](https://langchain-ai.github.io/langgraph/)
[![Qdrant](https://img.shields.io/badge/vector--db-Qdrant-red.svg)](https://qdrant.tech/)
[![PostgreSQL](https://img.shields.io/badge/database-PostgreSQL--16-blue.svg)](https://www.postgresql.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**EvidenceFlow AI** is an inspectable, verification-first RAG system for versioned PostgreSQL technical questions (versions 14, 15, and 16).

## Clean Unseen Benchmark Results (`benchmark_fresh_unseen_50.json`, 50 Cases)

All percentages below show exact counts on the clean, non-overlapping 50-case test set (`37` answerable cases, `13` expected refusals, `10` qualifier-bearing cases; zero tuning performed on this set):

| Configuration | Decision Accuracy | Answerable Coverage | Paraphrased (15) | Retrieval R@1 | Retrieval R@5 | MRR | Qualifier Pres. | Unexpected Answers | Median / P95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Legacy Dense (`0.60`, Offline, 3-rep)** | 68.0% (34/50) | 56.8% (21/37) | 2/15 | 86.5% (32/37) | 89.2% (33/37) | 0.8784 | 30.0% (3/10) | 0.0% (0/13) | 174.3 / 464.3 ms |
| **Hybrid Option 4 (`0.35`, Offline, 3-rep)** | 74.0% (37/50) | 64.9% (24/37) | 2/15 | **97.3%** (36/37) | **100.0%** (37/37) | **0.9865** | 30.0% (3/10) | 0.0% (0/13) | **120.5** / 1144.7 ms |
| **Hybrid Option 4 (`0.35`, Gemini ON)** | **94.0%** (47/50) | **91.9%** (34/37) | **7/15** strict<br>(**13/15** value-correct) | **97.3%** (36/37) | **100.0%** (37/37) | **0.9865** | **90.0%** (9/10) | 0.0% (0/13) | 1034.6 / 4540.5 ms |

> **Paraphrased (`paraphrased_no_identifier`, 15 cases) Breakdown (Gemini ON):** The scorer strictly checks whether the hidden PostgreSQL parameter name appears (`7/15` strict). Across the remaining 8 cases, **6 answers stated the exact right configuration value** without naming the unmentioned parameter (`13/15` value-correct), and **2 cases were false refusals** (`unseen_para_09` and `unseen_para_13`, rejected by the L1.5 verifier with `VALUE_MISMATCH`). Benchmark scorer and labels are unchanged.

See [baselines/README.md](baselines/README.md) and [docs/known-limitations.md](docs/known-limitations.md) for per-category breakdowns, historical baselines, and known limitations.

The production path combines:
1. **Input Guardrails & Thread Isolation**: Blocks prompt injections, unsupported versions, and off-domain inputs before retrieval, while binding HTTP `thread_id` ownership in a dedicated non-evicting Redis instance (`redis-security`).
2. **Qdrant Native Hybrid Search + Cross-Encoder Reranking**: Queries version-filtered Qdrant named vectors (`dense` `BAAI/bge-small-en-v1.5` + `sparse` `Qdrant/bm25` fused with RRF), reranked via `Xenova/ms-marco-MiniLM-L-6-v2` with exact-GUC fast-skip optimization (`Option 4`, `< 300 ms` offline median) or legacy `RETRIEVAL_MODE=dense`.
3. **5-Layer Scoped Redis Cache (`v4`)**: Keys exact (`L1`) and retrieval (`L3`) entries by normalized query, version scope, retrieval mode, score threshold, reranker model, and `RETRIEVAL_TRIM_TAIL`, validating cited passage SHA-256 hashes against PostgreSQL/Qdrant before serving hits at `$0` cost.
4. **L1/L1.5 & Selective L2 Verification + Append-Only Audit**: Enforces verbatim chunk-ID citations, typed numeric/unit verification, and selective cross-version/multi-source L2 arbitration before recording immutable `turns`, `step_ledger`, and `claim_audit` rows in PostgreSQL (and optional Neo4j memory).

---

## Architecture Overview

```mermaid
flowchart TB
    UI["Streamlit Demo UI (src/evidenceflow/ui/streamlit_app.py)"] -->|POST /v1/query + X-API-Key| API["FastAPI Server :8000 (/v1/query, /health, /metrics)"]
    API -->|Auth + Rate Limit + Thread Owner| SEC["Redis Security :6380 (noeviction)"]
    API -->|Run Turn| MR["memory_resolver (Optional Neo4j rewrite)"]

    MR -->|Follow-up error| ABS["abstention"]
    MR -->|Query| IG["input_guardrail (Injection / Version / Scope)"]
    IG -->|Blocked| ABS
    IG -->|Safe| CG["cache_gatekeeper (Redis :6379 L1-L5 v3 + SHA-256 check)"]
    CG -->|Validated Hit| OUT["Deliver Response + Cost ($0)"]

    CG -->|Miss / Disabled| SR{"structured_router (ENABLE_STRUCTURED_FAST_PATH)"}
    SR -->|Fast-path hit| VER
    SR -->|RAG Path| PLN["planner (Version scope + sub-queries)"]
    PLN --> RET["retriever (Qdrant Dense+Sparse RRF + MiniLM Reranker)"]
    RET -->|LOW_SCORE / MISSING_KEYWORD / VERSION_MISSING| ABS
    RET -->|Passages| CA["contradiction_analyst"]
    CA --> AW["answer_writer (Gemini / Offline Fallback)"]
    AW --> VER["verifier (L1 Citation + L1.5 Typed Value)"]
    VER -->|FAIL| ABS
    VER -->|PASS| JDG{"judge (Selective L2 Arbitration)"}
    JDG -->|REJECTED| ABS
    JDG -->|AFFIRMED / Bypassed| OUT
    ABS --> OUT

    OUT --> PG["PostgreSQL :5432 (Checkpoints, turns, step_ledger, claim_audit)"]
    OUT --> NEO["Neo4j :7687 (Entity & Claim Memory)"]
    RET --- QD["Qdrant :6333 (dense + sparse vectors)"]
    API --> OBS["Prometheus /metrics + Alerting"]
```

---

## Run It Yourself

### Option A — Instant Replay Demo (No Docker, No Backend, No API Key)
Browse real pre-recorded `/v1/query` responses captured from the running system (`docs/demo_replay.json`) with minimal dependencies (`requirements-replay.txt`):

```bash
pip install -r requirements-replay.txt
streamlit run src/evidenceflow/ui/replay_app.py
```

### Option B — Full Live Demo Locally (One Command)
Requires Docker Desktop (or Docker Engine) and [`uv`](https://docs.astral.sh/uv/). The script creates `.env` if missing (generating a local `API_KEY`), starts the Docker Compose stack, waits for `/health`, runs one-shot cache prewarm, and opens Streamlit at `http://127.0.0.1:8501`:

```powershell
# Windows PowerShell
.\scripts\run_demo_local.ps1
```

```bash
# macOS / Linux
chmod +x scripts/run_demo_local.sh
./scripts/run_demo_local.sh
```

> Add your optional `GEMINI_API_KEY` to `.env` for live Gemini synthesis. Leave it blank to run cleanly in deterministic offline fallback mode. In demo mode (`DEMO_MODE=true`), all Gemini calls in a single request share one **20-second deadline** (`DEMO_REQUEST_GEMINI_DEADLINE_SECONDS=20`) and default to `DEMO_FALLBACK_POLICY=abstain` (*"Gemini is busy, please try an example question."* with the Backup Mode badge).

---

## Run with Docker

You can run the full stack (`postgres`, `qdrant`, `neo4j`, `redis`, `redis-security`, and `app` exposing FastAPI on `:8000`) with one Docker Compose command. All backing stores bind to `127.0.0.1` only.

### 1. Create `.env` and fill in your credentials
```powershell
Copy-Item .env.example .env
```
Open `.env` and replace placeholder secrets (`POSTGRES_PASSWORD`, `POSTGRES_APP_PASSWORD`, `QDRANT_API_KEY`, `NEO4J_PASSWORD`, `REDIS_PASSWORD`, `REDIS_SECURITY_PASSWORD`, `API_KEY`, and optionally `GEMINI_API_KEY`).  
`docker compose up` fails immediately with a clear message if `.env` or any required secret is missing.

### 2. Start the stack
```powershell
docker compose up -d --wait
```
On first boot against clean volumes, the `app` container automatically runs PostgreSQL migrations, initializes the Neo4j schema, and loads the pre-computed Qdrant hybrid bundle ([chunks_fastembed_vectors.npz](data/processed/chunks_fastembed_vectors.npz)), falling back to live indexing only if the bundle is missing or mismatched. Subsequent restarts skip Qdrant indexing.

### 3. Check `/health`
```bash
curl -s http://127.0.0.1:8000/health
```
Expected response (`200 OK`):
```json
{"status":"ok","checks":{"postgres":"ok","qdrant":"ok","neo4j":"ok","redis":"ok","redis_security":"ok"}}
```

### 4. Query `/v1/query`
```bash
curl -s -X POST http://127.0.0.1:8000/v1/query \
  -H "Content-Type: application/json" \
  -H "X-API-Key: <your-API_KEY>" \
  -d '{"query":"What is the default value of shared_buffers in PostgreSQL 16?","version":"16"}'
```

### 5. Launch the Local Streamlit Demo Page
With the FastAPI service running (via `docker compose up -d --wait` or `uv run uvicorn evidenceflow.api.app:app --host 127.0.0.1 --port 8000`):
```powershell
uv sync --frozen
uv run streamlit run src/evidenceflow/ui/streamlit_app.py
```
For public or shared demo hosting, set `DEMO_MODE=true` in the Streamlit process environment so the API key stays strictly server-side, cache/memory toggles are hidden, and each browser session receives an isolated random `thread_id`. Streamlit also enforces per-visitor session limits (5s cooldown, 20 questions/hour, and 500-character query cap) on top of the global FastAPI rate limit and daily LLM budget ceiling, surfacing friendly notices when any limit is reached.

Open `http://127.0.0.1:8501` to ask questions or click built-in examples (normal, **version-mixup**, and **unsafe prompt-injection** cases), inspect the **VERIFIED / ABSTAINED** and **Backup Mode** badges, view expandable cited sources with SHA-256 hashes, and monitor per-request latency and cost.

### Demo Screenshots

**Verified grounded answer with cache hit ($0 cost) and expandable source citation:**

![EvidenceFlow Verified Answer Demo](docs/images/demo-verified-answer.png)

**Security guardrail blocking prompt injection before retrieval:**

![EvidenceFlow Prompt Injection Abstention](docs/images/demo-abstained-unsafe.png)

**Version-mixup guardrail catching a PostgreSQL 16 parameter queried against PostgreSQL 14:**

![EvidenceFlow Version Mixup Abstention](docs/images/demo-version-mixup.png)

---

## Infrastructure & Setup Guide

### 1. Prerequisites
- **Python 3.13+**
- **uv** (Ultra-fast Python package installer): `pip install uv` or `winget install astral-sh.uv`
- **Docker Desktop** (for containerized PostgreSQL, Qdrant, and Neo4j)

### 2. Environment Configuration
Create a `.env` file in the project root:
```env
# Gemini API Key (Optional; system gracefully falls back to deterministic offline synthesis)
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=text-embedding-004

# Embedding Provider: 'fastembed' (local 384-dim, zero API key) or 'gemini'
EMBEDDING_PROVIDER=fastembed

# PostgreSQL Settings (Checkpointer, Step Ledger & Claim Audit)
POSTGRES_USER=evidenceflow
POSTGRES_PASSWORD=evidenceflow_dev_secret
POSTGRES_DB=evidenceflow_db
POSTGRES_HOST=localhost
POSTGRES_PORT=5432

# Qdrant Vector Store Settings
QDRANT_HOST=localhost
QDRANT_PORT=6333
QDRANT_GRPC_PORT=6334

# Neo4j Settings (Tier 2 Conversational Graph Memory)
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=evidenceflow_graph_secret
```

> [!WARNING] Production Password Security & Refusal Guard
> The `*_secret` passwords (`evidenceflow_dev_secret`, `evidenceflow_app_secret`, `evidenceflow_graph_secret`) shown above are **local-dev placeholders only**. When `APP_ENV=production` (or `ENV=production`), the application strictly refuses to start if any of these placeholder passwords remain configured in `.env` or system environment variables.

### 3. Start Database Services via Docker Compose
EvidenceFlow includes pre-configured services with persistent volumes and healthchecks in `docker-compose.yml`:
```powershell
# Start PostgreSQL, Qdrant, and Neo4j in the background
docker compose up -d

# Verify all services are healthy
docker compose ps
```

Services exposed:
- **PostgreSQL 16**: Port `5432` (`evidenceflow-postgres`)
- **Qdrant Vector DB**: Port `6333` (REST) & `6334` (gRPC) (`evidenceflow-qdrant`)
- **Neo4j 5**: Port `7474` (Browser UI) & `7687` (Bolt) (`evidenceflow-neo4j`)

### 4. Install Dependencies
Run from the repository root. This creates or updates `.venv` using the versions in
[uv.lock](uv.lock), without upgrading or rewriting the lockfile.

```powershell
uv sync --frozen
```

### 5. Run Database Migrations
Initialize LangGraph checkpointer schemas, immutable audit tables, and append-only database triggers:
```powershell
uv run --frozen python -m evidenceflow.storage.migrate_postgres
```

### 6. Initialize the Corpus and Memory Schema
For a fresh setup, index the committed [corpus chunks](data/processed/chunks.jsonl)
into Qdrant and initialize Neo4j before running queries or integration tests:

```powershell
uv run --frozen python -m evidenceflow.ingestion.index_qdrant
uv run --frozen python -m evidenceflow.memory.init_neo4j
```

With `EMBEDDING_PROVIDER=fastembed`, the first indexing run downloads the local
embedding model; it does not need a Gemini API key. The indexing command creates
a missing collection or upserts stable passage IDs. It does not recreate an
existing collection.

### Updating an Existing Local Checkout
After changes are merged into the branch you use locally, pull from a clean
working tree and synchronize the virtual environment:

```powershell
git pull --ff-only
uv sync --frozen
docker compose up -d
docker compose ps
```

Keep your existing `.env`, embedding provider, and Docker volumes. These CI
configuration changes do not require rebuilding an already initialized local
database or corpus. Use steps 5-6 for a fresh setup or missing database resources.
Do not use `docker compose down -v`, `--drop`, or `--recreate` for a routine pull.
Restart any running EvidenceFlow Python/MCP process after pulling application-code
updates so it loads the new code; keep the existing database volumes.

To stop the local services without deleting their data:

```powershell
docker compose stop
```

### Cache-Key Compatibility (v2)

L1 exact-answer, L3 retrieval, and L4 embedding keys preserve the full input text:
punctuation, case, and whitespace are significant. For example, `=-1` differs from
`=1`, and SQL literals `'a b'` and `'a  b'` must not share a key. Identical requests
still reuse their entries; formatting-only variants intentionally miss rather
than relying on unsafe normalization.

The `SCOPE:v2`, `RETRIEVAL:v2`, and `EMBEDDING:v2` key namespaces separate new
entries from the legacy formats. Restart running Python/MCP processes after the
update; the current stores are in memory. No database migration, corpus
reindexing, or volume deletion is needed for this key change.

The public `normalize_query` helper and `normalized_query` metadata names remain
for compatibility, but now preserve literal text. Existing version/config/
guardrail/intent, retrieval top-k, and embedding-model scope rules remain in place.
Semantic vector matching and verified-claim keys are unchanged; this is not a
blanket cache-safety guarantee. See the [cache identity experiment](docs/experiments.md#literal-cache-key-identity-repair-2026-11-25).

### Cache Evidence Validation and MCP Access

Cache-hit validation requires a nonblank string hash for every citation and an
exact match with its live hash. Missing or malformed hashes reject the entry.
A missing cached hash evicts only that entry; a changed/missing live passage
uses the existing passage-based invalidation. Hash equality checks freshness,
not whether an answer is true. The check does not infer a missing stored hash
from today's corpus, validate digest syntax, or recompute document hashes.

`memory-cache-mcp` lookups now perform this validation before returning an answer.
Invalid hits return `{"status": "rejected", "hit": false, "error": "..."}` and are
evicted; valid hit/miss response fields remain compatible. Callers should treat a
rejected lookup as unavailable cached evidence, not serve the old answer. Reported
lookup latency includes validation.

MCP writes reject malformed payloads, apply the existing input/injection checks,
inspect actual live passages for matching hashes and version scope, and run the
existing deterministic answer verifier. Answer citation markers must match the
supplied evidence IDs. A rejected write does not replace a valid existing entry.
Dictionary answer payloads and the `chunk_id`/`sha256` citation aliases remain
supported. Rejections log to stderr and are passed to the audit logger as rejected,
not successful operations.

These checks use database reads and plain code, not LLM calls. Live evidence must
be available; MCP writes additionally fetch passage content from Qdrant. Roles
passed as tool arguments are **not authentication**: use this stdio server only
within a trusted local process boundary. Semantic hits, deeper verifier gaps, and
best-effort audit persistence remain limitations. Restart Python/MCP processes
after pulling; no database migration or volume deletion is required.

---

## Usage

### Run a Single Query
```powershell
uv run python -m evidenceflow.graph.workflow --query "What is the default of shared_buffers in Postgres 16?" --version "16"
```

### Run Multi-Turn with Process-Restart Checkpointing
```powershell
# Turn 1 on thread 'dba-session-1'
uv run python -m evidenceflow.graph.workflow --thread-id "dba-session-1" --query "What is max_connections in Postgres 16?" --use-checkpoint

# Graph state is persisted to PostgreSQL and isolated from other threads.
```

---

### FastMCP Read-Only Corpus Server (`corpus-mcp`)
EvidenceFlow exposes an inspectable, read-only Model Context Protocol (MCP) server over the versioned PostgreSQL documentation corpus:
- **Stdio Transport**: Clean standard I/O communication using JSON-RPC. All application and diagnostic logging is strictly routed to `sys.stderr` to prevent wire protocol corruption.
- **Read-Only Invariant**: All registered tools are strictly read-only. Mutation operations are prohibited.
  - *Storage Note*: Qdrant runs without an API key in local development; read-only enforcement at this layer is architectural (only search/point query APIs are invoked; no mutation handlers exist).
  - *Security Note*: Name-based tool validation is a pipeline contract guardrail, not a cryptographic or OS-level security boundary.
- **The Four Front-Desk Tools**:
  1. `list_versions`: Discovers indexed versions (`14`, `15`, `16`), chunk counts, and Qdrant storage health.
  2. `search_passages`: Hybrid dense + lexical retrieval with version filtering, query length limits (<= 500 chars), and result clamping (1 <= limit <= 20).
  3. `get_passage`: Direct point lookup from Qdrant by validated `chunk_id` (`^pg(14|15|16)-[a-z0-9_-]+$`).
  4. `diff_sections`: Side-by-side cross-version configuration comparison returning structured fields (`found_v1`, `found_v2`, `changed`, `default_v1`, `default_v2`) and a readable unified diff.

**Start the MCP Server**:
```powershell
uv run python -m evidenceflow.mcp.corpus_server
```

---

## Automated Testing & Benchmarks

### 1. Run the Full Test Suite
Runs unit, integration, and failure tests covering prompt injections, out-of-scope detection, value verifier normalization, RBAC role restrictions, append-only triggers, process-restart recovery, and thread isolation. Integration tests require the initialized services from the setup steps above:
```powershell
uv run --frozen pytest tests -v
```

The [GitHub Actions workflow](.github/workflows/ci.yml) uses uv `0.13.5`,
Python 3.13, and fresh PostgreSQL, Qdrant, and Neo4j service containers. It runs
migrations, indexes the committed corpus, and initializes the memory schema
before the full test suite and metric gate. CI selects local FastEmbed embeddings
and disables Gemini calls; these job-level settings do not change your local
`.env`. Test failures and metric regressions still fail the job.

CI caches the configured embedding model using the lockfile and embedding module
as the cache key inputs. Model preparation allows three attempts with five-minute
pauses to handle upstream download rate limits. The model cache is saved before
tests, after an offline load and vector-size check; indexing and tests then load
it with Hugging Face offline mode enabled.
This cache does not include corpus data, conversation history, or API keys.

### 2. CI Development Baseline (Gemini Off)

CI runs the 40-question development dataset after database initialization and
before the tests can alter database contents. Each question gets one discarded
warm-up and three timed executions: 40 warm-ups and 120 timed observations.
Gemini, conversational memory, the scoped answer cache, and checkpointing are
disabled. Normal model/connection warm-up is retained.

Download `dev-baseline-<run-id>-<attempt>` from the workflow run's **Artifacts**
section. Its `dev-baseline.json` records the commit, configuration, per-repeat
draft answers, citations, ranked retrieved passage IDs, observed version scope,
refusal information, and cache-hit flags. Draft text on a refused turn is audit
data, not an answer delivered to the user. An observed cache hit invalidates this
uncached benchmark; a missing report fails the upload step.

The active [development dataset](data/benchmarks/benchmark_dev_40.json) is v1.1:
24 supported answerable cases and 16 expected refusals. Every answerable label has
an exact reviewed `ground_truth_quote`; the two typical defaults retain their
kernel/initdb caveats. CI checks quote existence, passage version, value presence,
and content-hash integrity, not semantic entailment. `d22` and `d25` now require
abstention because their requested defaults are not established in the indexed
same-version references.

New baseline and ablation reports include `dataset_version` and `dataset_sha256`.
The latter hashes the entire parsed dataset as UTF-8 JSON with sorted object keys,
compact separators, and ASCII escaping; whitespace and object-key order do not
change it. Notes, labels, quotes, and question-array order do. Compare reports with
the same dataset identity, or explicitly separate the effect of relabeling.

These are deterministic diagnostic results, not Gemini synthesis measurements.
The legacy `overall_accuracy_pct` field measures answer/refusal decisions, not
factual correctness. Quality aggregates use the last timed repeat per question;
all timed observations are retained for inspection. L1 flags and citation markers
are not independent proof that claims are supported. CI latency is not a
production SLA or proof of a performance improvement across different runners.
Artifacts follow repository retention settings; retain the selected baseline
when recording comparisons in [experiments.md](docs/experiments.md).

The first capture is retained as
[baseline_dev_ci_45217948535.json](data/benchmarks/baseline_dev_ci_45217948535.json).
It contains 40 cases and 120 timed observations under the original v1.0 labels.
Its 90.0% decision accuracy is not a factual-correctness score. Applying v1.1 labels
to those unchanged outputs gives 95.0% decision agreement, entirely from the two
label corrections, not better answers. The original JSON is preserved unchanged;
see the [audit and label-only comparison](docs/experiments.md#development-label-audit-v11-2026-11-25).

The latest verified post-review captures are recorded in [docs/experiments.md](docs/experiments.md#controlled-gemini-on-dev-baseline--frozen-20-question-test-split-2026-12-03):
- **Controlled Gemini-ON Dev Baseline** ([dev_baseline_v1_1_gemini_on_post_review.json](data/benchmarks/dev_baseline_v1_1_gemini_on_post_review.json), commit `ded9ce8`, v1.1 40 questions): **39/40 (97.5%)** decision accuracy, **23/24 (95.8%)** expected-value presence, **100.0% Recall@5**, **0/16** false answers (`d08` overlapping-setting issue subsequently repaired in `f116f16`).
- **Frozen 20-Question Test Split — Gemini OFF** ([test_frozen_20_gemini_off.json](data/benchmarks/test_frozen_20_gemini_off.json), commit `f116f16`): **20/20 (100.0%)** decision accuracy, **10/13 (76.9%)** expected-value presence, **100.0% Recall@5**, **1.0000 MRR**, **179.6 ms** median latency.
- **Frozen 20-Question Test Split — Gemini ON** ([test_frozen_20_gemini_on.json](data/benchmarks/test_frozen_20_gemini_on.json), commit `f116f16`, `gemini-3.5-flash-lite`): **20/20 (100.0%)** decision accuracy, **13/13 (100.0%)** expected-value presence, **100.0% Recall@5**, **1.0000 MRR**, **100.0%** citation precision/coverage, **0/7** false answers, **1665.5 ms** median all-call latency (**2145.4 ms** answered).

### 3. Run the 40-Question Guardrail Benchmark Exam
Evaluates the entire pipeline against legitimate questions, prompt injections, fake technical features, and out-of-domain queries:
```powershell
uv run python -m evidenceflow.eval.run_guardrail_exam --delay 1.5
```

---

## Monitoring, Cost Estimates & Alerting

- **Metrics (`/metrics`)**: Protected by `X-API-Key` / Bearer authentication (returns Prometheus text by default or JSON via `/metrics?format=json`). All metric labels use fixed system values (`endpoint`, `status_code`, `outcome`, `stage`, `node`, `model`, `status`, `event`) and never include user-supplied text.
- **Query Log Privacy (`LOG_QUERY_TEXT`)**: Question text logging defaults to `false` when `APP_ENV=production` (`[redacted len=...]`) and `true` in `development`/`test` unless explicitly overridden.
- **Gemini Pricing & Free-Tier Disclaimer**: Default `GEMINI_INPUT_USD_PER_1M=0.30` and `GEMINI_OUTPUT_USD_PER_1M=2.50` match Google AI Studio paid list pricing for `gemini-3.5-flash-lite`, while validated cache hits always report `estimated_cost_usd=0.0`. **Note:** If you are running on the Gemini API free tier, Google bills `$0`, so `estimated_cost_usd` and daily spend counters are **reference estimates only** showing what equivalent paid usage would cost.
- **Alerts & Cooldown (`ALERT_COOLDOWN_SECONDS=300`)**: Webhook/Sentry alerts fire on `budget_exceeded`, `unhandled_exception`, `health_degraded`, `circuit_breaker_open`, and `gemini_quota_exceeded`, deduplicated per event type by `ALERT_COOLDOWN_SECONDS` and redacted to exclude user queries, API keys, and passwords.

---

## Auditability & Append-Only Invariants

Every conversation turn, node step, and verified claim is stored in PostgreSQL:
- `turns`: Stores final user queries, draft answers, turn numbers, and abstention codes.
- `step_ledger`: Stores node transitions, actions, status, decided_by (`rule`, `llm`, `fallback`), execution latency in milliseconds, token counts, and sanitized details. **`step_number` is a thread-wide sequential counter** that monotonically increments across all turns within a conversation thread (e.g. Turn 1: steps 1–5, Turn 2: steps 6–10).
- `claim_audit`: Stores the exact statement, cited chunk ID, chunk cryptographic SHA-256 hash, documented version, claimed values, and verifier code.

**Database-Level Immutability & Defense-in-Depth**:
- **Layer 1 (RBAC Least-Privilege Role)**: Application runtime connects as `evidenceflow_app` which possesses only `SELECT` and `INSERT` permissions on audit tables; `UPDATE`, `DELETE`, and `TRUNCATE` are revoked at the PostgreSQL engine privilege level.
- **Layer 2 (PL/pgSQL Engine Triggers)**: Row-level and statement-level triggers block all `UPDATE`, `DELETE`, and `TRUNCATE` operations on `turns`, `step_ledger`, and `claim_audit`, raising security violation exceptions if an operation is ever attempted.

---

## Known Limitations & Roadmap
- For documented edge cases, boundary sensitivity, and deferred items, see [docs/known-limitations.md](docs/known-limitations.md).
- For milestone tracking and progress, see [docs/ROADMAP.md](docs/ROADMAP.md).
- For evaluation benchmarks and threshold tuning experiments, see [docs/experiments.md](docs/experiments.md).
