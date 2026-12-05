---
title: "EvidenceFlow AI: Technical Review & Implementation Plan"
subtitle: "Correctness, evaluation, performance, and reliability roadmap"
date: "December 2026"
---

# Executive summary

EvidenceFlow AI is an evaluation-driven research assistant over PostgreSQL 14, 15 and 16 documentation. Its baseline combines LangGraph, FastEmbed, Qdrant dense retrieval, local BM25, reciprocal rank fusion (RRF), Gemini synthesis or deterministic offline fallback, L1 citation checks, L1.5 value checks, and PostgreSQL persistence. Neo4j supports conversational graph memory; MCP provides corpus and cache access.

**Recommendation:** retain the architecture, but evolve it toward typed evidence verification, independently evaluated semantic entailment, structured fact lookup, and adaptive inference. Do not add infrastructure merely to increase architectural complexity.

**Scope and evidence boundary:** this review is based on the supplied README, its reported experiments, and the preceding technical review. No source tree, actual GitHub URL, database schema, or benchmark JSON was independently inspected or executed. Commit IDs and results are author-reported, not reproduced. The module names, APIs, SQL, thresholds and test cases below are proposed scaffolding; reconcile them with the actual repository before implementing. Code snippets are illustrative, not a tested drop-in patch. The proposed performance targets are acceptance objectives, not forecasts. “Uncertified” means insufficient evidence, not necessarily broken or externally certified.

## Baseline to preserve

| Metric | Gemini ON | Gemini OFF |
|---|---:|---:|
| Frozen test decision accuracy | 20/20 (100%) | 20/20 (100%) |
| Expected-value presence | 13/13 (100%) | 10/13 (76.9%) |
| Recall@5 | 100% | 100% |
| MRR | 1.0000 | 1.0000 |
| Deterministic citation precision / coverage | 100% / 100% | Not reported |
| Unexpected answers | 0/7 | 0/7 (implied) |
| Median all-call latency | 1,665.5 ms | 179.6 ms |
| Median answered-call latency | 2,145.4 ms | Not reported |

Frozen test commit: `f116f16`; Gemini model as reported: `gemini-3.5-flash-lite`. Cache, memory and checkpointing were OFF. The offline median is 89.2% lower; the ON/OFF median ratio is 9.27. The three offline answerable cases missing expected values are a concrete quality gap. The two medians must not be mixed to predict a new workload's actual median.

Development set v1.1: 40 cases (24 answerable, 16 refusals). Original v1.0 capture `baseline_dev_ci_45217948535.json` reported 90% decision accuracy; applying v1.1 labels to unchanged outputs gives 95% agreement, not a code improvement. Post-review Gemini ON run at `ded9ce8`: 39/40 decision accuracy, 23/24 value presence, 100% Recall@5 and 0/16 false answers. `d22` and `d25` were relabeled to abstain; the overlapping-setting issue `d08` was subsequently repaired in `f116f16`. Preserve original artifacts and dataset hashes.

## Risk register

| Priority | Area | Evidence / action |
|---|---|---|
| P0 | Semantic verification | Documented limitation: numeric/citation checks do not prove entailment. Add typed facts and calibrated claim verification. |
| P0 | Benchmark validity | Frozen split is only 20 cases; independent semantic grading absent. Create a new held-out suite. |
| P0 | Numeric/context binding | Exact tokens repaired; default vs maximum, modality and scope need adversarial coverage. |
| P1 | Multi-turn memory | Tier 2/3 ablations not re-certified; test context correction and Neo4j contribution. |
| P1 | Semantic cache | Exact-key v2 repairs do not certify semantic hits; gate by structured intent. |
| P1 | Audit durability | Best-effort persistence and incomplete token accounting are documented. Test atomicity and idempotency. |
| P1 | Security | Rule-based injection detection, trusted local MCP boundary, local database security. Expand adversarial tests. |
| P1 | Retrieval robustness | Perfect retrieval on 20 cases; no harder-query proof. Test exact lookup, chunking and conditional reranking. |
| P1 | Offline synthesis | 10/13 expected-value presence. Diagnose failures and add structured rendering. |
| P1 | Performance | Median only; profile stages, tail latency, throughput and concurrency. |
| P2 | Corpus integrity | Stored hash comparison is not content recomputation. Add manifest and revision consistency. |
| P2 | Complexity | Quantify incremental benefit of Neo4j, cache and reranker before adding services. |

# 1. Correctness: typed claims and L2 semantic verification

## 1.1 Why the current verifier is insufficient

L1 validates citations and placement; L1.5 checks complete numeric tokens, supported number-word/unit equivalents and nearby setting matches. Repairs reject `8MB` matching `128MB`, `1` matching `-1` or `0.1`, and substantive uncited text after the final citation (`FAKE_CITATION`). These are valuable defenses; they cannot establish that a cited number has the requested meaning.

Illustrative evidence: a parameter typically defaults to 128 MB, with a kernel-dependent caveat. “The maximum is 128 MB”, “Every connection gets 128 MB”, and “It always defaults to 128 MB” contain the same value yet misstate the evidence. A passage may list a minimum of 1, default of 8, and maximum of 128: merely finding 128 near the setting is not enough. Test these cases against the real verifier; do not assume they currently pass.

## 1.2 Proposed implementation

Introduce a structured claim contract that binds the entity, version, attribute, value, units, conditions and citation to the precise supporting span. Use decimal arithmetic rather than floating point for exact comparisons. Do not convert special values such as -1 into generic numeric magnitudes: their documented semantics matter.

```python
# Proposed: evidenceflow/verification/contracts.py
from decimal import Decimal
from typing import Literal
from pydantic import BaseModel, Field

class EvidenceRef(BaseModel):
    chunk_id: str
    pg_version: Literal["14", "15", "16"]
    content_hash: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)

class Claim(BaseModel):
    claim_id: str
    text: str
    entity: str | None = None
    pg_version: Literal["14", "15", "16"]
    attribute: str | None = None  # default, min, max, enum, behavior
    value: Decimal | None = None
    unit: str | None = None
    modality: str | None = None  # typical, fixed, conditional, etc.
    conditions: list[str] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(min_length=1)
```

Add validation for span bounds (`0 <= start < end <= len(text)`), exact corpus revision, allowed units, version consistency and unique claim identifiers. The above is an internal contract, not permission to trust LLM-supplied fields. Extract or cross-check attributes against source facts; retain raw values and exact quote spans.

### Verification sequence

```text
Draft -> parse atomic claims and citation links
      -> L1: known citation IDs, scope, citation placement
      -> L1.5: typed attribute, value, unit, modality, conditions
      -> L2: claim vs evidence entailment / contradiction / unknown
      -> all required claims supported? -> durable commit -> deliver
         otherwise -> one bounded evidence-based repair or abstain
```

L2 should evaluate each proposition against its actual cited evidence, not the entire retrieved context. For multi-source claims, require each relevant source and explicit version scope. For compound claims, verify each conjunct and preserve caveats; check that decomposition covers the full delivered text. Numeric and structured checks stay mandatory even if L2 approves a claim. A verifier timeout or malformed result must not silently pass.

```python
# Proposed interface / pseudocode
async def verify_draft(draft, query_context, snapshot, deadline):
    claims = decompose_and_bind(draft, query_context)
    require_complete_claim_coverage(draft, claims)
    for claim in claims:
        passages = snapshot.resolve(claim.evidence)
        check_citations(claim, passages, query_context)
        check_typed_facts(claim, passages)
    results = await entailment_batch(claims, snapshot, deadline)
    return decide_fail_closed(claims, results)
```

### Model choices and calibration

| Candidate | Benefit | Limitation |
|---|---|---|
| Structured rules | Low latency, explainable | Domain-specific, cannot verify open-ended explanations |
| Local DeBERTa-style NLI | No external API, batchable | Technical-domain calibration required |
| Independent LLM judge | Flexible interpretation | Cost, latency, prompt injection and correlated errors |
| Human review | Independent reference | Expensive and difficult to scale |

Start with a local NLI candidate or an independent judge and a human-labeled claim-pair validation set. Record entailment/neutral/contradiction, model revision, thresholds, evidence ID, score, and decision rationale. Calibrate thresholds on validation only; choose thresholds based on unsupported-claim false acceptance versus unnecessary refusal. Do not assume a score is a calibrated probability. Evaluate local and LLM approaches against the same held-out claim pairs. Route uncertain cases to a bounded escalation path if quality warrants it.

### Regression tests and exit criteria

| Test | Required result |
|---|---|
| Correct default, correct version, full caveat | Accept |
| Same numeric value but wrong attribute | Reject |
| Negation, inverted comparison, wrong subject | Reject |
| True value with omitted required qualifier | Reject or repair |
| Unsupported statement before/after valid citation | Reject |
| Correct claim with wrong-version citation | Reject |
| Multiple claims, one unsupported | No unchecked output |
| Equivalent allowed unit conversions | Accept |
| Unknown unit, sign, range, special sentinel mismatch | Reject |
| Verifier unavailable or malformed | Bounded fallback/abstention |

Exit: all deterministic adversarial fixtures pass; independent held-out claim support target >=98%, human factual correctness target >=95%, with error categories and confidence intervals. Report supported-answer coverage alongside false acceptance to avoid a verifier that simply refuses everything.

# 2. Independent evaluation and benchmark generalization

## 2.1 Existing evidence and uncertainty

A perfect score on 20 questions is weak evidence of broad reliability. Under an illustrative independent Bernoulli sampling assumption, the 95% Wilson interval for 20/20 is about 83.9%-100%; for 7/7 refusals it is 64.6%-100%; for 100/100 it is 96.3%-100%. Curated benchmark cases are not necessarily independent or representative; these intervals do not establish deployment performance.

The current metric gate evaluates some of the same features as the verifier, creating possible circularity. Keep deterministic metrics for fast regression detection, but independently grade semantic correctness, required caveats, completeness, and unsupported content. Do not use the generator's own confidence as the gold label.

## 2.2 Dataset plan

| Category | Proposed cases |
|---|---:|
| Configuration/default values | 60 |
| Conceptual explanations | 40 |
| Cross-version comparisons | 50 |
| Multi-hop reasoning | 40 |
| Conditional values/exceptions | 40 |
| Ambiguity | 30 |
| Unsupported/fictional features | 40 |
| Direct injection | 30 |
| Indirect injection | 30 |
| Multi-turn follow-ups | 60 |
| Long context | 40 |
| Total | 460 |

These are proposed case counts, not existing results. Treat multi-turn sessions separately: record both sessions and turns, and split by session. A practical first release is a 100-case independent suite plus a dedicated 30-session multi-turn suite; expand toward the full matrix. Group by parameter, document section, paraphrase family and session before splitting to avoid leakage. Retain the original frozen 20 as historical regression cases; create a fresh test split unseen during development. Tune on development/validation, not the new held-out test. Independently review labels and evidence with PostgreSQL-knowledgeable reviewers; use two reviewers for a subset, resolve disagreements, and track agreement.

## 2.3 Proposed evaluation record

```json
{
  "id": "new-001",
  "question": "What is the typical default of shared_buffers in PG16?",
  "version_scope": ["16"],
  "expected_decision": "answer",
  "required_claims": [
    {"entity": "shared_buffers", "attribute": "default",
     "value": "128", "unit": "MB", "modality": "typical",
     "required_qualifier": "may vary with kernel limits"}
  ],
  "forbidden_claims": ["absolute default", "maximum allowed value"],
  "gold_evidence": [
    {"chunk_id": "REPLACE_WITH_ACTUAL_ID",
     "quote": "REPLACE_WITH_REVIEWED_EXACT_QUOTE"}
  ],
  "group_id": "shared_buffers-default",
  "review_status": "pending"
}
```

Do not include placeholder evidence in an active test dataset. Verify the exact reviewed quote, version and hash against the committed corpus before freezing. Allow multiple valid evidence passages and answer paraphrases. Label ambiguous and unanswerable cases explicitly; distinguish unsupported, invalid, unsafe and clarification-required decisions if the application supports them.

## 2.4 Metrics and reporting

| Metric | Definition / purpose |
|---|---|
| Decision accuracy | Correct answer/refusal decisions / total |
| Answerable coverage | Answered expected-answer cases / all expected-answer cases |
| Unexpected-answer rate | Answers on expected-refusal cases / expected-refusal cases |
| Claim support precision | Supported delivered claims / delivered claims |
| Required claim recall | Required claims correctly expressed / required claims |
| Factual correctness | Independently graded correct answers, denominator declared |
| Qualifier preservation | Required caveats correctly retained / required caveats |
| Recall@k | Retrieved relevant evidence / gold evidence, specify aggregation |
| MRR | Mean reciprocal rank of first relevant result |
| Citation precision/coverage | Evidence support and required citation coverage; define denominators |
| p50/p95/p99 | Latency quantiles, separate answered/refused/cache paths |
| Cost per useful answer | Total attributable model cost / correctly answered cases |

Include confusion matrices, per-category results, error examples, counts and uncertainty. Report coverage and accuracy together. Store raw per-case outputs, retrieved ranked IDs, gold and observed scope, latency, model and verifier versions, run seed/config, corpus and dataset hashes, git commit, cache flags and reviewer decisions. Preserve dataset identity using canonical JSON (`sort_keys=True`, compact separators, `ensure_ascii=True`) as described by the README. Do not mix comparisons across dataset revisions or runner hardware. For paired comparisons, use paired bootstrap or McNemar's test where appropriate; group resampling by session or question family.

# 3. Multi-turn state and graph-memory certification

## 3.1 What is not yet established

PostgresSaver persistence proves state storage/recovery when tested; it does not establish correct pronoun resolution, version changes, topic switches or long-range reference handling. The frozen test disabled memory and checkpointing. Neo4j's incremental benefit over explicit LangGraph state is unmeasured in the supplied evidence.

## 3.2 Proposed context contract

```python
# Proposed: evidenceflow/graph/context.py
from pydantic import BaseModel, Field

class ConversationContext(BaseModel):
    thread_id: str
    active_entities: list[str] = Field(default_factory=list)
    active_versions: list[str] = Field(default_factory=list)
    resolved_intent: str | None = None
    context_revision: int = 0
    evidence_ids: list[str] = Field(default_factory=list)
    needs_clarification: bool = False
```

Use explicit current-turn corrections over earlier inferred context; keep the original query and resolved query separate in logs. Treat memory as untrusted context, not as evidence or instructions. Do not promote an unverified previous answer into a fact. If multiple entities or versions are plausible, ask for clarification or abstain under the existing policy. Version changes and corrections must invalidate affected derived context and cache scope. Ensure tenant ownership checks precede checkpoint reads when deployed remotely.

### Example session fixture

| Turn | Question | Expected resolved state |
|---|---|---|
| 1 | What is work_mem in version 16? | work_mem, 16 |
| 2 | What about version 14? | work_mem, 14 |
| 3 | Does it apply to every operation? | work_mem, 14, behavior |
| 4 | Now explain maintenance_work_mem. | new entity, appropriate retained/explicit scope |
| 5 | Compare their defaults. | both entities; ambiguity policy if scope unclear |
| 6 | Actually, use version 15. | version 15 correction |
| 7 | Forget earlier settings. | clear prior entities from active context |

Test process restart between turns, interleaved threads, repeated questions, stale graph edges, correction and reset. Measure exact entity/version resolution, full-session success, error propagation, recovery accuracy, topic switches and cross-thread leakage.

## 3.3 Ablations

| Configuration | Context/state | Checkpoint | Neo4j | Cache |
|---|---|---|---|---|
| A | Stateless | Off | Off | Off |
| B | In-process conversation | Off | Off | Off |
| C | Same conversation state | On | Off | Off |
| D | Same + graph memory | On | On | Off |
| E | Same + validated cache | On | On | On |

Ablation B separates conversation-state benefit from durable checkpointing. Compare identical sessions, corpus, prompts, generator and verifier; reset stores between runs. Measure cold/warm behavior independently. If D shows little quality gain over C, simplify or make Neo4j optional. Re-certify Tier 2/3 claims only after recorded experiments, not just passing a restart test.

# 4. Cache correctness and corpus integrity

## 4.1 Exact versus semantic cache

Preserve the v2 exact-text behavior (`SCOPE:v2`, `RETRIEVAL:v2`, `EMBEDDING:v2`), including whitespace, punctuation and case. Query `=-1` differs from `=1`; SQL literals `'a b'` and `'a  b'` differ. The v2 change does not guarantee semantic cache safety. High similarity can hide default/maximum, negation, entity, version or sign mismatches.

### Proposed cache admission policy

1. Resolve query context and scope before cache lookup; do not reuse another thread's context-dependent output.
2. Exact hits require matching full text, intent, version, security policy and compatible pipeline identity.
3. Semantic hits require same typed intent, entities, attributes, versions, numbers, signs, modality and relevant context; ambiguity is a miss.
4. Fetch current evidence hashes in a batch; reject missing, blank, mismatched or malformed cached hashes.
5. Revalidate the cached response against the new resolved question and current verifier policy. Never serve a rejected result.
6. If any gate fails, perform fresh retrieval and synthesis; evict only appropriate entries. Preserve a valid entry when an invalid write is attempted.

```python
# Proposed policy; illustrative, not current key format
import hashlib, json

def key(scope: dict, literal_query: str) -> str:
    payload = {"scope": scope, "query": literal_query}
    encoded = json.dumps(payload, sort_keys=True,
                         separators=(",", ":"), ensure_ascii=True)
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    return "SCOPE:v3:" + digest
```

Use a new namespace only when changing compatibility rules; do not alter the existing v2 implementation without migration analysis. Include corpus revision, embedding and generator revision, prompts, verifier/routing configuration, intent, requested versions, context identity and applicable policy/tenant scope. Some may already exist; inspect the actual key builders. Hashing a query is not anonymization of sensitive content.

## 4.2 Content integrity versus freshness

Stored hash agreement is not content recomputation. If source text changes while stored hash metadata remains unchanged, equality checks can miss it. Define a canonical passage-byte representation and an immutable manifest containing corpus revision, source URL, document version, passage ID and SHA-256. Recompute on ingestion; verify against the manifest during audit sampling or high-assurance reads. Publish a complete new corpus generation atomically (or use revision-filtered reads and a controlled switch). Pin each turn to one generation; retain old generation long enough for in-flight reads. Do not silently combine two generations.

### Cache regression suite

| Case | Expected result |
|---|---|
| Exact same query/scope | Reuse if evidence valid |
| Formatting-only difference | Distinct exact key |
| Default vs maximum or negation | Semantic miss |
| Version or entity changes | Miss |
| Context changes despite same literal | Miss or re-resolve |
| Blank/missing cached hash | Reject and evict entry |
| Changed/missing live passage | Reject and invalidate by passage |
| Text edited with unchanged hash metadata | Detect via integrity check |
| Invalid MCP write over valid entry | Reject; preserve valid entry |
| Verifier revision changes | Miss or explicit re-verification |

Report hit rate, false-hit rate, cache-validation overhead and cold/warm latency. Initially disable semantic answer reuse for high-risk exact facts unless typed intent equivalence is proven. Retrieval caching may be lower risk but still needs scope validation and evidence freshness.

# 5. Retrieval and structured knowledge extraction

## 5.1 Improve retrieval only where evidence warrants it

The reported Recall@5 and MRR are already saturated on the frozen test, so additional retrieval features cannot demonstrate a quality gain there. Build hard negatives: nearly identical setting names, paraphrases, version changes, multi-hop questions, rare settings, long passages and missing caveats. Measure each query family separately.

| Experiment | Proposed implementation | Main trade-off |
|---|---|---|
| Exact setting lookup | Identify known parameter and filter by version | Fast, precise; limited to explicit entities |
| Hybrid retrieval | Current dense + BM25 + RRF baseline | Robust general retrieval |
| Conditional reranking | Cross-encoder on top 20-30 candidates, retain 3-5 initially | Better ordering vs extra inference |
| Native sparse search | Evaluate Qdrant sparse indexing and hybrid query | One indexing lifecycle vs migration cost |
| Adaptive top-k | Set evidence requirements by question type | Less context vs missed evidence |
| Hierarchical chunking | Section and setting boundaries, parent context | Better caveat retention vs longer passages |

Candidate reranker: `BAAI/bge-reranker-v2-m3` or a smaller local cross-encoder. Verify dependency/model compatibility, model license, CPU/GPU memory and latency locally before selecting. Do not assume this model is optimal. Tune thresholds and initial candidate counts on validation data only. For comparisons, require enough evidence from every requested version; do not let one version dominate global top-k.

## 5.2 Proposed ingestion changes

Extract stable fact records from parameter-level documentation while retaining the original passage and exact evidence span. Build a reviewed parser for the documentation structure; preserve multiple conditional facts when the source has no unconditional default. Maintain version, raw value, normalized value, unit, attribute, modality, conditions, evidence offsets, hash and corpus revision. Do not infer missing defaults from another version or from a running database's configuration.

```sql
-- Proposed migration; adapt to actual schema and migration framework.
CREATE TABLE configuration_facts (
    id BIGSERIAL PRIMARY KEY,
    corpus_revision TEXT NOT NULL,
    pg_version TEXT NOT NULL CHECK (pg_version IN ('14','15','16')),
    parameter_name TEXT NOT NULL,
    attribute_type TEXT NOT NULL,
    raw_value TEXT NOT NULL,
    normalized_value NUMERIC,
    unit TEXT,
    modality TEXT NOT NULL,
    condition_text TEXT,
    source_chunk_id TEXT NOT NULL,
    source_hash TEXT NOT NULL,
    span_start INTEGER NOT NULL CHECK (span_start >= 0),
    span_end INTEGER NOT NULL CHECK (span_end > span_start),
    review_status TEXT NOT NULL DEFAULT 'pending',
    UNIQUE (corpus_revision, pg_version, parameter_name,
            attribute_type, source_chunk_id, span_start)
);
CREATE INDEX idx_fact_lookup ON configuration_facts
    (corpus_revision, pg_version, parameter_name, attribute_type);
```

Add foreign keys if the actual corpus catalog supports them. The table may contain multiple conditional facts; a lookup must not silently select the first row. Explicitly validate evidence hashes, provenance and review status before rendering. Reject unknown or conflicting attribute records unless the answer can explain the conditions using supported sources.

```sql
-- Parameterized query (psycopg-style placeholders).
SELECT raw_value, unit, modality, condition_text,
       source_chunk_id, source_hash, span_start, span_end
FROM configuration_facts
WHERE corpus_revision = %s AND pg_version = %s
  AND parameter_name = %s AND attribute_type = %s
  AND review_status = 'approved';
```

A typed fact extractor and deterministic template writer can serve simple lookups without Gemini. For cross-version comparison, resolve facts independently for each version, preserve caveats, and render a separately cited result for each side. If either side lacks evidence, follow the existing comparative abstention policy. For explanations or novel combinations of evidence, retain hybrid RAG.

### Extraction validation

- Inspect all automatically extracted defaults and conditional attributes against reviewed exact quotes before admitting them to the fast path.
- Test units, special values, enums, negation, ranges, duplicated names, section boundaries, and missing or multiple facts.
- Reconcile corpus generation with the fact table and search index; publish only after integrity checks pass.
- Track extraction coverage and precision on unseen settings. Report unsupported queries rather than silently generating a value.

# 6. Adaptive routing and offline quality

## 6.1 Proposed request flow

```text
User query -> identity/scope -> input guardrail -> context resolution
           -> validated cache lookup
           -> intent router
               |-- exact fact: reviewed SQL facts + template
               |-- comparison: per-version facts + cited template
               `-- explanation: hybrid retrieval -> Gemini synthesis
           -> unified evidence verification (L1 + typed L1.5 + L2)
           -> bounded repair / abstention if verification fails
           -> durable audit + checkpoint finalization
           -> response; only verified results eligible for cache/memory
```

Treat cached answers as candidates, not trusted bypasses. All paths must satisfy the applicable verification and audit contract. A deterministic template backed by fully verified typed facts may avoid expensive NLI only if that exemption is explicitly tested and documented. The router must fail to a safe reasoning or abstention path when intent is ambiguous. Keep no-API offline behavior when Gemini is disabled.

```python
# Proposed: evidenceflow/graph/router.py (pseudocode)
async def route(ctx, snapshot):
    hit = await validated_cache_lookup(ctx, snapshot)
    if hit is not None:
        return Candidate("cache", hit)
    if ctx.intent in {"exact_fact", "comparison"}:
        facts = await lookup_reviewed_facts(ctx, snapshot)
        if covers_all_requested_attributes(facts, ctx):
            return Candidate("structured", render_cited(facts))
    evidence = await retrieve(ctx, snapshot)
    if not sufficient(evidence, ctx):
        return Abstain("INSUFFICIENT_EVIDENCE")
    if ctx.gemini_enabled:
        return Candidate("llm", await synthesize(ctx, evidence))
    return Candidate("offline", offline_render(ctx, evidence))
```

`Candidate`, `Abstain`, `ctx` and other functions are conceptual interfaces. Integrate with actual LangGraph state and conditional edges. Use explicit result types rather than mixing draft text with a final response. Make the overall deadline and retry budget visible in the state. On failed verification, a single bounded repair using evidence may be attempted; re-run every required check after repair. No repeated retries merely to get an answer past the verifier.

## 6.2 Performance hypothesis and measurement

At present, Gemini ON median all-call latency is 1,665.5 ms and OFF is 179.6 ms. If 70% of a hypothetical workload had 180 ms service time and 30% had 1,666 ms, the arithmetic weighted service time would be about 626 ms. This is an illustrative model using median proxies, not a predicted workload mean or median. It excludes routing, fact lookup, verification and persistence overhead. Measure real per-request distributions and route selection before making any speedup claim.

Investigate the three offline value-presence failures first. Classify whether they are retrieval, extraction, rendering, or completeness errors. Adaptive routing should be evaluated on a fresh test set against Gemini always-on and offline always-on, with paired correctness and latency measurements. Target >=95% offline expected-value presence and no deterioration in supported-claim precision or answerable coverage.

# 7. Profiling and scalability

## 7.1 Instrument before optimizing

Use existing step ledger timings to establish a baseline. Record monotonic elapsed time for guardrail, context resolution, embedding, dense lookup, BM25, RRF, reranker, LLM, verification, audit commit, cache validation and end-to-end delivery. Capture counters separately for retries and failures. Avoid placing raw user queries or secrets in metric labels.

```python
# Proposed minimal timing helper; export to tracing separately.
from time import perf_counter_ns
from contextlib import contextmanager

@contextmanager
def timed(stage, record):
    started = perf_counter_ns()
    status = "ok"
    try:
        yield
    except BaseException:
        status = "error"
        raise
    finally:
        record(stage, status, (perf_counter_ns()-started)/1e6)
```

Make record emission safe so instrumentation does not mask original errors. Use OpenTelemetry spans and low-cardinality Prometheus metrics if helpful; use structured logs/ledger for high-cardinality IDs. Exclude sensitive content. Test instrumentation itself.

## 7.2 Optimization backlog

| Optimization | Condition for adopting |
|---|---|
| Parallel dense/BM25 retrieval | Independent operations and measured net gain |
| Concurrent per-version retrieval | Version comparison requires both sources |
| Connection pooling | Profiling shows repeated connect overhead |
| Long-lived Qdrant/Gemini clients | Thread/task safety and lifecycle documented |
| Persistent embedding model | Avoid repeated startup/model loading |
| Batch embeddings | Ingestion throughput is bottleneck |
| Batch hash and evidence reads | Per-citation round trips dominate |
| Conditional reranking/NLI | Quality improvement justifies latency |
| Context compression | Required evidence/caveats still preserved |
| Structured output | Validated parsing with lower repair rate |
| Bounded cache TTL/size | Control resource use; not a substitute for validation |
| Metadata indexes / EXPLAIN | Slow query identified; benchmark query plan |

Example: independent dense search at 60 ms and BM25 at 30 ms take 90 ms sequentially, ideally 60 ms concurrently before overhead. Actual timings may differ. Use async I/O for network calls, measured bounded execution for CPU work, timeouts and cancellation. Do not run blocking CPU operations directly on an async event loop. Verify that connection pool and thread safety constraints are respected.

## 7.3 Load-test design

Create a local harness or thin service adapter (only if needed); use Locust or k6 where an HTTP interface exists. Keep CLI startup benchmarks separate from a long-lived process. Exercise concurrency 1, 5, 10, 25, 50 subject to hardware/API limits, with defined arrival rates and test duration. Measure warm and cold runs, cache hit/miss, exact facts, comparisons, complex explanations, refusals and mixed workloads. Capture model rate limiting and retries. Report p50, p95, p99, throughput, error rate, CPU, memory, database connections, cache hit/false-hit rate, cost and time to first token if streaming exists. Do not stream unchecked content before final verification.

For comparisons, pin runner hardware, corpus, model revision, dependency lock, feature flags, connection state and workload seed. Repeat runs and report sample count and uncertainty. The existing 40-case CI process (one discarded warm-up and three timed executions per question) is a useful regression benchmark, not a concurrent load test. Profile both Gemini ON/OFF and separate answered versus refused latency.

# 8. Security, MCP and trust boundaries

## 8.1 Documented limitations and threat model

Rule-based injection detection is not comprehensive. Retrieved content, previous memory, cache entries and user input are untrusted data; none may override system policies. Local Qdrant has no API key in the documented setup, corpus MCP is read-only by exposed tool design, and caller-provided role arguments do not authenticate users. Thread isolation is not equivalent to tenant authorization.

Threats include direct/indirect injection, corrupted or poisoned corpus, unauthorized checkpoint or cache access, fake citations, excessive requests, secret leakage and malicious cached output. Test obfuscation, language variation, retrieved-content instructions, persistent memory injection, fabricated source references, version spoofing and oversized inputs. Treat safe refusal of benign questions as an error category, not a success.

## 8.2 Implementation controls

| Control | Implementation approach |
|---|---|
| Tool allowlist | Expose only documented read-only corpus operations; validate arguments |
| Corpus provenance | Approved ingestion source, manifest, revision pinning |
| Instruction separation | Delimit evidence, typed outputs, never execute retrieved instructions |
| Input/output policy | Existing rules plus tested adversarial screening and verification |
| Authentication | Before remote exposure, authenticate at transport/service boundary |
| Authorization | Server-side principal-to-resource ownership, not tool role argument |
| Tenant isolation | Scope thread, cache, graph memory and audit reads/writes by principal |
| Resource bounds | Query length, top-k, token budgets, request rate, timeouts |
| Secrets | Environment/secret manager, redaction, non-placeholder prod credentials |
| Network access | Private DB networks, least privilege, TLS/auth where applicable |

Keep stdio diagnostic logs on stderr; never contaminate JSON-RPC stdout. Preserve the corpus MCP constraints (query length <=500, results clamped 1-20, validated chunk ID) and write validation in memory-cache MCP. Test invalid writes do not replace valid existing entries. Before a remote deployment, enforce authentication and authorization independently of MCP's argument-level contract. Add unauthorized thread-ID, cross-tenant cache and direct-database access tests. These controls are proposed, not verified as absent or present in the source.

# 9. Audit durability, transactions and recovery

PostgreSQL `turns`, `step_ledger`, and `claim_audit` are documented as append-only for the application role through SELECT/INSERT grants and mutation-blocking triggers. This protects inserted records; it does not establish audit completeness or protection against privileged administrators. The README acknowledges best-effort persistence. Exact checkpoint/ledger transaction boundaries are unknown.

## 9.1 Proposed consistency model

Define durable execution IDs, idempotency keys, explicit status events and thread ownership. Each logical step gets a stable logical ID; retry attempts have separate attempt numbers. Serialize concurrent updates to a thread or use a tested atomic sequence allocator; do not calculate step numbers by unsynchronized `MAX()+1` queries. Keep audit records append-only: write new events rather than updating existing audit rows.

```sql
-- Illustrative constraints; inspect existing schema and data first.
-- Consider unique logical step identity and separate attempt records.
CREATE UNIQUE INDEX ux_ledger_thread_step
    ON step_ledger (thread_id, step_number);
```

Confirm column names, semantics, historical duplicates and migration compatibility before applying. If repeated steps legitimately have distinct rows, use an execution/attempt key rather than collapsing meaningful events. Do not weaken existing append-only triggers to make a migration easier.

### Finalization sequence

1. Generate candidate and verify evidence; create immutable logical execution identity.
2. Persist final decision, required audit evidence and a durable delivery record in one transaction when feasible. If PostgresSaver uses a separate transaction, explicitly reconcile checkpoint and audit state via durable events or an outbox.
3. Commit before returning a successful final answer under the high-assurance policy. If required persistence fails, return a documented service failure, not a success with missing audit.
4. Cache/memory updates are idempotent, validated and recoverable; they do not replace audit truth.
5. On retry/restart, recover the execution by idempotency key, avoid duplicate logical delivery, and append attempt events as needed.

An outbox needs an idempotent consumer and recovery tests. Acknowledging an answer before durable commit may reduce latency but weakens the audit guarantee. Explicitly choose the failure policy and measure commit overhead.

## 9.2 Fault injection and tests

| Fault | Required behavior / assertion |
|---|---|
| Gemini timeout / rate limit | Bounded retries with backoff; safe fallback or abstain |
| Qdrant unavailable | No unsupported response; clear failure reason |
| PostgreSQL unavailable | Enforce defined durability policy; no false success |
| Neo4j unavailable | Explicitly degraded mode or refusal as configured |
| Embedding model unavailable | Controlled error or validated fallback |
| Passage disappears during verify | Reject affected answer |
| Invalid cached evidence | Evict appropriately; fresh retrieval |
| Malformed model output | Bounded repair or abstention |
| Process killed mid-turn | Recover; no duplicate logical side effects |
| Concurrent same-thread queries | Monotonic unique logical steps, correct isolation |
| Corpus revised mid-turn | Single pinned revision or safe retry |
| Checkpoint saved, audit fails | Reconcile or mark incomplete; no untracked success |
| DB commit succeeds, response lost | Idempotent replay policy |
| App tries UPDATE/DELETE/TRUNCATE | Database rejects operation |

Use Docker-backed tests, controlled dependency mocks and optionally Toxiproxy. Preserve service logs and per-fault ledger events. Run permission tests using the real application role, not the migration owner. Validate that every delivered answer has its required committed audit records and every crash path has a recoverable status or an explicit failure.

# 10. Model cost and token accounting

The current token fields do not prove full coverage. Instrument all hosted calls: planning, rewriting, answer generation, verification, memory extraction, hosted embeddings, retries and fallback invocations. Use provider-reported usage when available; mark unknown counts rather than defaulting to zero. Track prompt/model revisions, pricing schedule and attributable costs separately; local compute cost is not necessarily zero.

```json
{
  "trace_id": "example-trace",
  "node": "answer_writer",
  "provider": "google",
  "model": "gemini-3.5-flash-lite",
  "input_tokens": 1250,
  "output_tokens": 180,
  "retry_count": 0,
  "latency_ms": 1450,
  "estimated_cost_usd": null,
  "pricing_revision": null,
  "usage_source": "provider",
  "cache_hit": false
}
```

These values are illustrative. Calculate cost from verified price units and actual model usage, including applicable cached input or additional token categories. Report cost per useful correct answer, not simply cost per API call. Test exact call count versus trace count with mocked provider responses, failures and retries. Do not claim total-cost savings until coverage and pricing calculations are independently checked.

# 11. Implementation integration map

The following paths are proposals, not verified existing modules. Preserve actual package conventions and avoid duplicate functionality.

| Proposed module / change | Responsibility |
|---|---|
| `verification/contracts.py` | Typed evidence and atomic claims |
| `verification/typed_facts.py` | Attribute, value, unit, qualifier binding |
| `verification/entailment.py` | Batched L2 interface, calibration and fail-closed result |
| `ingestion/extract_facts.py` | Source-bound fact extraction and provenance |
| `storage/fact_repository.py` | Parameterized, version/revision-scoped lookups |
| `graph/context.py` | Explicit entity/version/intent resolution |
| `graph/router.py` | Cache, structured, compare, reasoning routes |
| `cache/admission.py` | Typed equivalence and evidence freshness |
| `ingestion/manifest.py` | Content hash and corpus generation validation |
| `storage/finalize.py` | Durable execution and idempotent finalization |
| `observability/metrics.py` | Stage timing, model usage and trace correlation |
| `eval/independent.py` | Gold claims, semantic metrics and grading |
| `eval/multiturn.py` | Session evaluation and feature ablations |
| `eval/load.py` | Workload runner and latency/resource reporting |
| `tests/` | Adversarial, integration, cache, concurrency and fault suites |

Known README entry points to retain: `evidenceflow.graph.workflow`, `evidenceflow.storage.migrate_postgres`, `evidenceflow.ingestion.index_qdrant`, `evidenceflow.memory.init_neo4j`, `evidenceflow.mcp.corpus_server`, `evidenceflow.eval.run_guardrail_exam`. Review `docs/ROADMAP.md`, `docs/experiments.md`, `docs/known-limitations.md` and recorded benchmark JSON before editing.

## Suggested test fixtures and CI gates

```text
tests/verification/test_typed_claims.py
tests/verification/test_entailment_adversarial.py
tests/ingestion/test_fact_provenance.py
tests/graph/test_adaptive_routing.py
tests/graph/test_context_resolution.py
tests/cache/test_semantic_admission.py
tests/storage/test_audit_recovery.py
tests/integration/test_fault_injection.py
tests/integration/test_thread_concurrency.py
```

Keep deterministic tests fast and API-free by using fake entailment/provider implementations. Separately run actual model quality tests with a pinned candidate revision. Mock tests establish behavior under specified inputs; they do not establish real model semantic quality. Run Docker integration tests against initialized PostgreSQL, Qdrant and Neo4j, and maintain independent evaluation reports as artifacts.

```bash
# Existing documented commands (not new module commands)
uv sync --frozen
docker compose up -d
docker compose ps
uv run --frozen python -m evidenceflow.storage.migrate_postgres
uv run --frozen python -m evidenceflow.ingestion.index_qdrant
uv run --frozen python -m evidenceflow.memory.init_neo4j
uv run --frozen pytest tests -v
uv run python -m evidenceflow.eval.run_guardrail_exam --delay 1.5
```

Use migration/index initialization only for fresh setups or when a documented migration requires it; routine pulls retain .env and volumes. Never use destructive volume deletion as a routine upgrade step. Existing CI uses frozen dependencies, local FastEmbed, Gemini OFF and fresh service containers. Preserve its baseline and upload behavior; add new CI gates without comparing incompatible datasets or runner conditions.

# 12. Prioritized implementation roadmap

Implement as small reviewable changes. Use feature flags, benchmark each change against the previous configuration, and document reversibility. Do not bundle a retrieval migration, new verifier and new router in one experiment.

| Phase | Workstream | Deliverable / exit gate |
|---|---|---|
| 0 | Reproduce baseline | Exact commit/config/dataset/corpus hashes; raw reports; known failure inventory |
| 1 | Independent evaluation | Reviewed development/validation/test splits; adversarial fixtures; reproducible metrics |
| 2 | Typed L1.5 verification | Source-bound attributes and caveats; deterministic negative tests pass |
| 3 | L2 semantic layer | Calibrated claim verifier; independent semantic results and refusal trade-offs |
| 4 | Multi-turn and cache | Context contract, safe cache admission, checkpoint/Neo4j/cache ablations |
| 5 | Structured fact fast path | Reviewed extracted facts, deterministic templates, adaptive router A/B evaluation |
| 6 | Performance tuning | Stage profiling, justified optimizations, mixed-workload load tests |
| 7 | Reliability/security | Durable finalization, idempotency, fault tests, token accounting, auth if deployed |
| 8 | Release evaluation | Fresh held-out report, documented limits, reproducible setup and migration notes |

### Implementation checklist

- [ ] Freeze baseline commit, reports, dataset and corpus identity.
- [ ] Add independent gold-claim dataset and rubric; separate test from tuning.
- [ ] Reproduce numeric and contextual binding counterexamples.
- [ ] Implement typed claims, value/attribute checks, exact evidence spans and qualifiers.
- [ ] Calibrate L2 and measure unsupported-claim acceptance and unnecessary refusals.
- [ ] Add multi-turn context, process restart, corrections, and cross-thread tests.
- [ ] Run graph-memory/checkpoint/cache ablations; justify or simplify components.
- [ ] Harden semantic reuse and corpus revision integrity.
- [ ] Diagnose the three missing offline values; add reviewed fact extraction.
- [ ] Implement adaptive routing and compare with ON/OFF baselines.
- [ ] Profile each stage; optimize only measured bottlenecks.
- [ ] Verify durable audit, retries, concurrency and dependency failure policy.
- [ ] Complete model usage instrumentation and cost validation.
- [ ] Add production auth, tenant controls and load tests only if deploying remotely.
- [ ] Publish final controlled evaluation with caveats and raw artifacts.

## Suggested acceptance metrics

| Metric | Current reported | Proposed target |
|---|---|---|
| Held-out test size | 20 | 200-500 representative cases over time |
| Decision accuracy | 100% on 20 | >=98% larger held-out |
| Human-graded factual correctness | Not independently measured | >=95% |
| Claim-level evidence support | Not independently measured | >=98% |
| Offline expected-value presence | 76.9% | >=95% |
| Recall@5 / MRR | 100% / 1.0 on 20 | >=95% / >=0.90 on harder cases |
| Multi-turn context accuracy | Not re-certified | >=95% |
| Version-scope accuracy | Not separately established | 100% dedicated tests |
| Fast-path p50 | Not measured | <=250 ms |
| Gemini-path p50 | 1,665.5 ms all calls | <=1,500 ms under comparable conditions |
| Gemini-path p95 | Not reported | <=3,000 ms |
| Model-call accounting coverage | Incomplete | 100% instrumented call attempts |
| Cross-thread leakage | Tests reported; scope uncertain | Zero observed in isolation suite |
| Required audit completeness | Not certified | 100% in durability tests |

These are engineering objectives only. Define minimum sample sizes and answerable-coverage guardrails before tuning. For p95/p99 use sufficient observations. Zero observed leakage does not prove zero risk; production readiness requires threat and operational review. New verification can increase latency; if correctness improves at a justified cost, adjust performance budgets transparently rather than bypass checks.

# 13. Features to defer and final assessment

Do not add multi-agent swarms, extra vector databases, Redis, Kafka, Kubernetes, reinforcement learning, a larger LLM, or broad new domains unless measurements establish a need. Fine-tuning is not the first response to missing claim semantics or weak benchmark design. A single explicit workflow with strong verification is easier to evaluate and operate.

The preceding review assigned qualitative ratings of 9/10 as a graduate portfolio project, 8/10 as an AI engineering prototype, 6/10 as an independently validated research system and 4.5/10 as a production-ready system. These are subjective design impressions, not audited scores. More meaningful evidence is the proposed independent evaluation, ablation study and reliability report.

## Five highest-value changes

1. Typed claims and calibrated L2 semantic verification.
2. Larger independent, reviewed evaluation with required caveats and error analysis.
3. Structured PostgreSQL facts and adaptive inference for simple vs complex questions.
4. Multi-turn certification and evidence-aware semantic cache safeguards.
5. End-to-end durability, security, failure, latency and cost measurement.

The project's strongest future identity is **adaptive, evidence-verified RAG with structured facts and selective LLM inference**. Improve the components already present before adding more. Retain the existing single-turn benchmarks as regression evidence, not a blanket correctness guarantee.

## Reference reading and verification points

- Repository documentation: `docs/ROADMAP.md`, `docs/experiments.md`, `docs/known-limitations.md` (not independently opened for this review).
- PostgreSQL 16 resource consumption documentation: <https://www.postgresql.org/docs/16/runtime-config-resource.html> (check exact default qualifiers and source quotes).
- ALCE, *Enabling Large Language Models to Generate Text with Citations*: <https://arxiv.org/abs/2305.14627> (citation and answer evaluation concepts).
- Qdrant documentation: <https://qdrant.tech/documentation/> (hybrid/sparse retrieval and reranking; check installed version).
- OWASP GenAI Security Project: <https://genai.owasp.org/> (prompt injection and RAG security threats).
- LangGraph documentation: <https://docs.langchain.com/> (durable execution, checkpointing and retry semantics; verify installed version).

These are reference starting points, not evidence that the proposed code has been integrated or tested.
