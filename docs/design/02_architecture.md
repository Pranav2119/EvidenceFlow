# Stage 2: System Architecture & Data Flow

This document details the multi-turn conversational flow, component boundaries (plain code vs. LLM), the Neo4j memory schema, and the five-layer scoped cache as currently implemented in the repository.

---

## 1. End-to-End Conversation Flow

The system processes queries through four explicit paths:
1. **Cache Hit Path** (Deterministic, 0 LLM calls, in-memory `ScopedCacheManager` + live DB hash validation)
2. **Structured Fast-Path** (Optional `ENABLE_STRUCTURED_FAST_PATH=true` lookup against reviewed `TypedFactRecord` facts in PostgreSQL, still verified by `verifier_node`)
3. **Full RAG & Verification Path** (Deterministic planning, hybrid retrieval, contradiction analysis, Gemini/fallback synthesis, L1/L1.5 verification, and selective L2 arbitration)
4. **Abstention Path** (Triggered when input guardrails fail, evidence is missing/low-score, or verification rejects)

```mermaid
flowchart TD
    UserQuery["User Input Query + Session ID"] --> MemCheck{"enable_memory?"}
    MemCheck -->|"Yes"| MemoryResolver["memory_resolver (Code + Neo4j: Pre-flight Guard & Follow-up Rewrite)"]
    MemoryResolver -->|"Ambiguous / Guard Blocked"| AbstainNode["abstention_node --> END"]
    MemoryResolver -->|"Resolved / Passthrough"| InputGuard["input_guardrail (Code: Injection / Version / Scope)"]
    MemCheck -->|"No"| InputGuard

    InputGuard -->|"Blocked"| AbstainNode
    InputGuard -->|"Allowed"| CacheCheck{"enable_cache?"}

    CacheCheck -->|"Yes"| CacheGatekeeper["cache_gatekeeper (In-Memory L1/L2 Lookup + Live SHA-256 Hash Check)"]
    CacheGatekeeper -->|"Valid Hit"| ReturnCache["Deliver Cached Response (0 LLM Calls) --> END"]
    CacheGatekeeper -->|"Miss / Stale Evicted"| FastPathCheck{"ENABLE_STRUCTURED_FAST_PATH?"}
    CacheCheck -->|"No"| FastPathCheck

    FastPathCheck -->|"Yes"| StructuredRouter["structured_router (Postgres TypedFactRecord Lookup)"]
    StructuredRouter -->|"Matched"| L1Verifier
    StructuredRouter -->|"No Match / Fallback"| PlannerNode["planner (Plain Code: Version Scope & Sub-queries)"]
    FastPathCheck -->|"No"| PlannerNode

    PlannerNode --> RetrieverNode["retriever (Qdrant Dense + Local BM25 RRF)"]
    RetrieverNode -->|"No Chunks / Low Score / Missing Keyword"| AbstainNode
    RetrieverNode -->|"Passages Found"| ContradictionNode["contradiction_analyst (Gemini or Deterministic Fallback)"]

    ContradictionNode --> AnswerWriter["answer_writer (Gemini Flash-Lite or Deterministic Fallback)"]
    AnswerWriter -->|"Draft Answer + [^chunk_id] Citations"| L1Verifier["verifier (Plain Code: L1 Citation + L1.5 Typed Value Checks)"]

    L1Verifier -->|"Failed"| AbstainNode
    L1Verifier -->|"Passed + L2 Triggered"| L2Judge["judge (Selective L2 Gemini or Deterministic Fallback)"]
    L1Verifier -->|"Passed (No L2 Needed)"| Persist["Post-Turn Persistence (run_pipeline)"]

    L2Judge -->|"REJECTED"| AbstainNode
    L2Judge -->|"REVISED"| L1Verifier
    L2Judge -->|"AFFIRMED"| Persist

    Persist -.->|"Sync Write"| PostgresAudit[("Postgres Checkpointer, turns, step_ledger, claim_audit")]
    Persist -.->|"Sync Write (if enabled)"| Neo4jMemory[("Neo4j Memory Graph")]
    Persist -.->|"In-Memory Populate (if enabled)"| CacheMem[("ScopedCacheManager (Process Memory)")]
```

---

## 2. Honest Division: Agent / LLM vs. Plain Code

Not every step in an AI workflow should call an LLM. Using deterministic code where rules suffice reduces latency, cost, and unpredictability.

| Component | Nature | Current Implementation | Justification |
| :--- | :--- | :--- | :--- |
| **Memory Resolver** | **Plain Code + Neo4j** | `memory_resolver.py` + `graph_client.py` (Cypher) | Resolves pronoun follow-ups against prior Neo4j turns after pre-resolution security checks. |
| **Input Guardrails** | **Plain Code** | `input_guardrail.py` (regex, version allowlist, domain anchors) | Sub-millisecond deterministic filtering for injections, unsupported versions, and off-domain queries. |
| **Cache Gatekeeper** | **Plain Code** | `cache_gatekeeper.py` + `ScopedCacheManager` (**in-memory** Python) + `CompositeCorpusDatabase` (Postgres/Qdrant hash check) | Never asks an LLM if a cache hit is valid; verifies live chunk SHA-256 hashes deterministically. |
| **Structured Router** | **Plain Code** | `router.py` + `fact_repository.py` (PostgreSQL) | Optional fast path serving reviewed `TypedFactRecord` facts, still routed through `verifier`. |
| **Planner** | **Plain Code** | `planner.py` (regex version extraction & snake_case sub-queries) | Deterministic version scoping (`14`, `15`, `16`) and parameter sub-query extraction without LLM latency. |
| **Retriever / Reranker**| **Plain Code** | `retriever.py` + `qdrant_client.py` + `bm25.py` (RRF + exact boost) | Version-filtered dense Qdrant search fused with local Okapi BM25 via Reciprocal Rank Fusion. |
| **Contradiction Analyst**| **LLM + Fallback** | `contradiction.py` (Gemini JSON analysis or deterministic diff) | Compares cross-version parameter defaults/options and logs `SUPERSEDES`/`CONTRADICTS` edges to Neo4j. |
| **Answer Writer** | **LLM + Fallback** | `answer_writer.py` (Gemini or `deterministic_fallback_answer`) | Synthesizes answers strictly bound to `[^chunk_id]` citations; fails closed when evidence is absent. |
| **L1 / L1.5 Verifier** | **Plain Code** | `verifier.py` + `typed_facts.py` + `entailment.py` | Verifies citation existence, placement, `Decimal` unit equivalences, sentinels, and polarity/modality. |
| **Judge (L2)** | **Selective LLM + Fallback** | `judge.py` (Gemini arbitration or `evaluate_l2_deterministic`) | Triggered only on cross-version/contested/low-confidence/multi-source claims (`should_invoke_l2_judge`). |
| **Persistence & Cache Fill**| **Sync Post-Step** | End of `run_pipeline()` in `workflow.py` | Writes Postgres `turns`/`step_ledger`/`claim_audit`, Neo4j turn graph, and in-memory cache synchronously. |

---

## 3. Neo4j Conversational Memory Graph Schema

Instead of dumping conversation transcripts into the LLM prompt, EvidenceFlow AI structures multi-turn dialogue as a knowledge graph in Neo4j. This prevents context window bloat and allows precise entity-level lookups.

```mermaid
graph LR
    Turn1["(:Turn {id: 't1', index: 1})"] -->|"FOLLOWS_UP"| Turn2["(:Turn {id: 't2', index: 2})"]
    Turn1 -->|"HAS_QUESTION"| Q1["(:Question {text: 'How do I configure wal_compression in v14?'})"]
    Q1 -->|"SCOPED_TO"| V14["(:Version {name: 'PostgreSQL 14'})"]
    Q1 -->|"CONCERNS"| Entity["(:Entity {name: 'wal_compression', type: 'ConfigParam'})"]
    
    Turn1 -->|"PRODUCED"| C1["(:Claim {text: 'wal_compression accepts on, off, pg_lz, lz4', verdict: 'VERIFIED'})"]
    C1 -->|"SUPPORTED_BY"| P1["(:Passage {id: 'pg14_wal_001', hash: 'a1b2c3...'})"]
    P1 -->|"BELONGS_TO"| V14
    
    Turn2 -->|"HAS_QUESTION"| Q2["(:Question {text: 'Did that change in v16?'})"]
    Q2 -->|"FOLLOWS_UP_ON"| Q1
    Q2 -->|"SCOPED_TO"| V16["(:Version {name: 'PostgreSQL 16'})"]
    Q2 -->|"CONCERNS"| Entity
    
    P2["(:Passage {id: 'pg16_wal_005', hash: 'e5f6g7...'})"] -->|"SUPERSEDES"| P1
    P2 -->|"BELONGS_TO"| V16
    
    C2["(:Claim {text: 'v16 adds zstd compression support', verdict: 'VERIFIED'})"] -->|"SUPPORTED_BY"| P2
    C2 -->|"EXTENDS"| C1
```

### Multi-Turn Resolution Example:
1. **Turn 1**: User asks: *"How do I configure `wal_compression` in PostgreSQL 14?"*
   - At the end of `run_pipeline()`, `neo4j_record_turn` creates `(:Turn {index: 1})`, `(:Question)`, and links to `(:Entity {name: 'wal_compression'})` and `(:Version {tag: '14'})`.
2. **Turn 2**: User asks: *"Did that change in 16?"*
   - The prompt contains ambiguous anaphora (*"that"*).
   - `memory_resolver` runs pre-resolution security guards, then `resolve_entity_for_turn()` inspects Neo4j and finds the immediate prior answered `(:Turn)` focused on `wal_compression`.
   - `memory_resolver` rewrites the query into a self-contained question referencing `wal_compression` in PostgreSQL 16 (with `prior_version="14"`), so downstream `planner` and `retriever` stay stateless.

---

## 4. Five-Layer Scoped Cache Design (Currently In-Memory)

Caching in RAG is risky: storing responses by raw query string can return stale or cross-version answers when documentation, configurations, or guardrails change.

`ScopedCacheManager` (`src/evidenceflow/cache/manager.py`) currently implements all **5 layers in process-local Python memory** (they reset on process restart and are not yet backed by Redis, Qdrant, or Neo4j):

| Layer | Current Store | Scope / Key Structure | Value Stored | Invalidation Trigger |
| :--- | :--- | :--- | :--- | :--- |
| **1. Exact Match** | In-memory `LRUCache` (`OrderedDict`) | `SCOPE:v2` HMAC-SHA256 of `(VersionScope, ConfigVersion, GuardrailVersion, Intent, LiteralQuery)` | `ExactCacheEntry` (Response + Citations) | Corpus patch/eviction, config/guardrail bump, LRU eviction |
| **2. Semantic Cache** | In-memory `list` (FIFO eviction + numpy cosine) | Embedding cosine similarity $\ge 0.96$ + `VersionScope`/`Intent` + `admission.py` guard | `SemanticCacheEntry` (Response + Citations) | Corpus patch/eviction, admission guard mismatch |
| **3. Retrieval Cache** | In-memory `LRUCache` (`OrderedDict`) | `RETRIEVAL:v2` HMAC-SHA256 of `(LiteralQuery, VersionScope, TopK)` | `RetrievalCacheEntry` (`passage_ids` + scores) | Passage invalidation, LRU eviction |
| **4. Embedding Cache** | In-memory `LRUCache` (`OrderedDict`) | `EMBEDDING:v2` SHA-256 of `(ModelName, LiteralText)` | `EmbeddingCacheEntry` (`list[float]`) | Model version bump, LRU eviction |
| **5. Verified-Claim Cache**| In-memory `dict` | `(Entity, Attribute, Version)` | `VerifiedClaimEntry` (Claim + `passage_id` + `chunk_hash`) | Passage invalidation |

### Zero-LLM Deterministic Hit Validation:
When Layer 1 or Layer 2 signals a match in `cache_gatekeeper_node`, it is **not** immediately returned. `validate_cache_hit()` (`src/evidenceflow/cache/validator.py`) checks `config_version`, `guardrail_version`, and every cited `chunk_hash` against live corpus records in `CompositeCorpusDatabase` (PostgreSQL `corpus_chunks` with Qdrant fallback), evicting stale entries deterministically with 0 LLM calls.

---

## 5. Standardized Abstention Protocol

When the system cannot verify a claim from grounded evidence, `abstention_node` (`src/evidenceflow/graph/nodes/abstention.py`) returns a standardized Markdown refusal and populates `is_abstained=True`, `abstention_code`, and `abstention_reason` on `EvidenceFlowState`.

Active `abstention_code` values in the codebase include:
- Input & Scope: `INJECTION`, `OUT_OF_SCOPE`, `UNSUPPORTED_VERSION`, `AMBIGUOUS_FOLLOWUP`
- Retrieval: `MISSING_KEYWORD`, `VERSION_MISSING`, `LOW_SCORE`
- Synthesis & Verification: `FAKE_CITATION`, `VALUE_MISMATCH`, `NO_SUBSTANTIVE_EVIDENCE`, `L2_REJECTED`, `ABSTAINED`
