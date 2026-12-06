# EvidenceFlow AI: Project Roadmap & Progress Tracker

## Learning Mode & Execution Protocol
Every Day/Task strictly follows this 3-phase cadence:
1. **Upfront Grounding (Start)**: 3-5 line concept explanation + concrete real-world scenario BEFORE writing code or running shell commands.
2. **Step-by-Step Verifiable Build**: Isolated feature branches (`feat/day-X-feature-name`), surgical diffs, and automated tests.
3. **Closing Retrospective (End)**:
   - 2-3 Explain-back questions for interview defense.
   - Comprehensive detailed summary with real-world examples, input/output traces, and failure modes caught.
   - Push to feature branch and open GitHub PR.

---

## Design & Specification Stages
- [x] **Stage 1**: Concept, USP, and Architectural Justifications (`docs/design/01_concept_and_usp.md`)
- [x] **Stage 2**: System Architecture, Multi-turn Flow, Neo4j Graph, and 5-Layer Cache (`docs/design/02_architecture.md`)
- [x] **Stage 3**: File-Level Repo Structure & Core Skeletons (Pydantic schemas, Workflow, FastMCP, Cache Validator) (`docs/design/03_repo_structure_and_skeletons.md`)
- [x] **Stage 4**: Day-wise Roadmap per Tier in Learning Mode Format (`docs/design/04_daywise_roadmap.md`)
- [x] **Stage 5**: Evaluation Plan (Metrics, Splits, Ablation, Non-inferiority, Failure-tests) (`docs/design/05_evaluation_plan.md`)
- [x] **Stage 6**: Portfolio Packaging (README, ADRs, 2-minute Demo Script, Top 10 Interview Q&A) (`docs/design/06_portfolio_packaging.md`)
- [x] **Stage 7**: Resume Bullet Templates & ATS Keywords (`docs/design/07_resume_and_ats.md`)

---

## Build Tiers Overview

> Checked historical milestones record implementation progress, not current certification of every capability or benchmark claim. The correctness review below takes precedence for readiness.

### Tier 1: Measure First (Baseline Pipeline & Corpus Ingestion)
- [x] Day 0: Tooling installs (pinned uv/Python, Docker Compose, Git init, .env validation)
- [x] Day 1: Versioned PostgreSQL Documentation parser & chunker with SHA-256 hashes
- [x] Day 2: Qdrant vector store with dense search and version payload filters (BM25 sparse leg was wired in during Day 4 Fix 3; Day 2 originally ran dense-only)
- [x] Day 3: Baseline LangGraph state machine (`Planner` -> `Retriever` -> `AnswerWriter` -> `L1Verifier`)
- [x] Day 4: Abstention mechanism and guardrails v1: input guard, retrieval keyword/score guard, per-citation value-binding verifier (L1.5), fail-closed fallback, standardized abstention routing. Tuning set: 0 wrong answers / 0 wrong refusals (optimistic, tuned on). Fresh held-out set: 4/15 wrong refusals and 1/9 wrong answers before fixes. Known weak spots in docs/known-limitations.
- [x] Day 5: PostgreSQL checkpointer, step ledger, and claim-evidence audit trail tables
- [x] Day 6: FastMCP `corpus-mcp` read-only server
- [x] Day 7: Benchmark v1 with deterministic scoring & baseline measurements recorded in `experiments.md` (Tier 1 Certified)

### Tier 2: The Differentiator (Memory & 5-Layer Cache)
- [x] Day 8: Neo4j conversational graph memory (`:Turn`, `:Question`, `:Entity`, `:Claim`, `:Version`), discrete ACID transactions, explicit setting precedence, ambiguity detection, and non-inferiority evaluation against single-turn dev benchmark
- [x] Day 9: 5-Layer scoped cache implementation with composite HMAC keys (L1 Exact Match, L2 Semantic, L3 Retrieval, L4 Embedding, L5 Verified-Claim)
- [x] Day 10: Zero-LLM deterministic cache hit validator & automatic stale-chunk eviction
- [x] Day 11: FastMCP `memory-cache-mcp` server with role-based write isolation
- [x] Day 12: Cache collision trap tests & document patch staleness tests
- [x] Day 13: Tier 2 Ablation study: Baseline vs. +Memory vs. +Cache vs. +Both (Non-inferiority analysis)

### Tier 3: Stand Out (Cross-Version Reasoning & Advanced Evaluation)

- [x] Day 14: Contradiction Analyst agent with `SUPERSEDES` and `CONTRADICTS` graph edges
- [x] Day 15: Independent L2 Judge for contested claims (selective activation via ADR-005)
- [x] Day 16: Benchmark comparison: EvidenceFlow vs. pgvector + full-text vs. recursive SQL
- [x] Day 17: External API FastMCP server with rate-limiting & schema validation
- [x] Day 18: CI regression test gate (preventing recall/groundedness regressions) & release packaging

### CI Reproducibility Follow-up (2026-11-23)
- [x] Configure image-compatible health checks, frozen dependency installation, committed-corpus indexing, and Neo4j schema initialization before CI tests.
- [x] Validate the frozen Windows environment and collect all 248 tests without changing application logic or dependency versions.
- [x] Verify container startup, dependency installation, and PostgreSQL migrations in GitHub Actions; add bounded model preparation and caching after observing Hugging Face download rate limits.
- [x] Complete a passing Docker-backed CI run: [run 45172813930](https://github.com/Pranav2119/EvidenceFlow/actions/runs/45172813930), commit `aa83738`, passed 249 tests and all configured metric gates, with one warning. No tests or quality thresholds were weakened.

### Interview-Readiness Correctness Review (2026-11-23)
- [x] Repair the equal-defaults/changed-options comparison and verify seven focused regression cases locally.
- [x] Verify the comparison repair in the full GitHub CI suite, keeping all integration tests and metric gates enabled.
- [x] Repair evaluator value matching, scalar/list scoring, uncached baseline controls, and unsupported statistical-success reporting; verify 41 focused local tests.
- [x] Publish the evaluator repair as `cb4c996` and verify [CI run 45192610092](https://github.com/Pranav2119/EvidenceFlow/actions/runs/45192610092): 275 tests and all configured metric gates passed.
- [x] Prepare development-only CI capture with per-repeat evidence records, observed-cache-hit rejection, honest metric labels, and failure-safe temporary settings; verify 47 focused local tests.
- [x] Publish and verify remaining repair batches in full CI (`29234d0`, `ded9ce8`, `f116f16`: judge re-verification, `d30`/`d40` guardrails, L2 semantic-cache safety, cache-hit citation scoring, complete Gemini token accounting, `h19`/`h10`/`h14` retrieval & `doc_type` fixes, atomic `step_ledger` advisory locking, and overlapping-setting verifier binding).
- [x] Record the first fresh offline development baseline before RAG behavior changes: [run 45217948535](https://github.com/Pranav2119/EvidenceFlow/actions/runs/45217948535), 40 cases / 120 timed observations, with the original JSON retained and 281 full-suite tests passing.
- [x] Audit all 40 development labels against indexed evidence/scope; revise to v1.1 with 24 supported answers and 16 refusals, preserving queries and the v1.0 baseline. Record exact support quotes, qualified defaults, and the label-only rescore; 50 focused tests pass locally.
- [x] Verify the v1.1 label/provenance patch in [CI run 45648118532](https://github.com/Pranav2119/EvidenceFlow/actions/runs/45648118532): 284 tests and all metric gates passed; the artifact's dataset fingerprint and all 120 observations were checked. Label corrections do not establish application improvement.
- [x] Reproduce and repair deterministic fallback's overlapping-name definition bonus; 14 focused tests pass, and saved-passage replays verify `vacuum_cost_limit=200` without changing the verifier.
- [x] Verify the fallback repair in [CI run 45651481101](https://github.com/Pranav2119/EvidenceFlow/actions/runs/45651481101): 292 tests and all metric gates passed. Same-v1.1 comparison fixes only `d01`/`d02`; all retrieval rankings and other 38 case outputs are unchanged. Decision agreement is 40/40 on this development set, not universal factual accuracy.
- [x] Repair lossy L1/L3/L4 key identity with approved literal-text semantics and v2 namespaces. Verify 67 focused local checks, including meaningful-query collisions, legacy-key isolation, staleness, and exact-hit routing without fresh pipeline work.
- [x] Verify key repair `4facf10` in [CI run 45660978685](https://github.com/Pranav2119/EvidenceFlow/actions/runs/45660978685): 318 tests and all gates passed. All 120 uncached development observations retain their answers/evidence/verdicts; missing-hash and MCP validation remain separate open findings.
- [x] Repair missing/invalid hash acceptance and MCP validation bypasses; check live evidence and existing guard/verifier results before MCP writes, reject/evict bad reads, and log rejection status. 103 focused local tests pass.
- [x] Verify evidence/MCP repair `97fb050` in [CI run 45809498665](https://github.com/Pranav2119/EvidenceFlow/actions/runs/45809498665): 345 tests and all gates passed; all 120 uncached development answers/evidence/verdicts remain unchanged. Caller authentication, deeper verifier gaps, and semantic-cache safety remain separate findings.
- [x] Repair partial-value matching, ignored numeric counts, and uncited trailing text; align deterministic-judge/scorer matching and per-version fallback citations. 95 focused local tests pass; all 72 saved accepted development answers still pass verification.
- [x] Verify value/citation repair `613f1cc` in [CI run 45863511959](https://github.com/Pranav2119/EvidenceFlow/actions/runs/45863511959): 369 tests and all gates passed, with all 120 development outcomes unchanged. The confirmed verifier finding is closed; semantic correctness and the remaining groups are not certified.
- [x] Establish the separately controlled Gemini-ON development baseline (`ded9ce8`, `dev_baseline_v1_1_gemini_on_post_review.json`): 39/40 (97.5%) decision accuracy, 23/24 (95.8%) expected-value presence, 100.0% Recall@5, 0/16 false answers, 0 fallbacks; caught `d08` overlapping-setting verifier issue subsequently fixed in `f116f16`.
- [x] Execute the frozen 20-question single-turn test split (`f116f16`, `benchmark_test_frozen_20.json`): Gemini-OFF achieved 20/20 (100.0%) decision accuracy, 100.0% Recall@5, 1.0000 MRR, and 10/13 (76.9%) expected-value presence (`179.6 ms` median); Gemini-ON achieved 20/20 (100.0%) decision accuracy, 13/13 (100.0%) expected-value presence, 100.0% Recall@5, 1.0000 MRR, 100.0% citation precision/coverage, and 0/7 false answers (`1665.5 ms` median all-call / `2145.4 ms` answered).
- [x] Implement and wire improvements from `EvidenceFlow_AI_Improvement_Plan.md` and verify against live Docker services (PostgreSQL 16, Qdrant 1.13.2, Neo4j 5.26.0): migrations `001`–`006` applied (`Total: 7`), `754` approved `configuration_facts` rows extracted (`rev-395ff6d76df5`), `422` full-suite tests passed in offline CI mode (`APP_ENV=test`, Gemini OFF), `evidenceflow.eval.ci_gate` passed all quality gates (`100.0%` groundedness, `90.0%` Recall@5, `0.0%` cache false-hit rate, `100.0%` abstention accuracy), frozen 20-question offline benchmark ([test_frozen_20_gemini_off_after.json](data/benchmarks/test_frozen_20_gemini_off_after.json)) improved expected-value presence from `10/13 (76.9%)` to `13/13 (100.0%)` (`20/20` decisions, `115.0 ms` median), and live Gemini-ON frozen benchmark ([test_frozen_20_gemini_on_after.json](data/benchmarks/test_frozen_20_gemini_on_after.json)) achieved `20/20 (100.0%)` decision accuracy, `13/13 (100.0%)` value presence, `100.0%` Recall@5 / MRR `1.0000`, `100.0%` citation precision & coverage, `0` fallbacks, and `913.8 ms` all-call median (`1672.1 ms` answered median).
- [x] Build and run the initial 100-case corpus-verified independent evaluation suite ([benchmark_independent_100.json](data/benchmarks/benchmark_independent_100.json), zero query/GUC overlap with dev-40 and frozen-20, `review_status="corpus_verified"`): Gemini-OFF baseline ([independent_100_gemini_off.json](data/benchmarks/independent_100_gemini_off.json)) achieved `73.0%` decision accuracy (`CI95: [0.6357, 0.8073]`), `67.7%` answerable coverage, `17.1%` unexpected answer rate, `56.9%` required claim recall, `36.7%` qualifier preservation, `0` forbidden violations (`144.62 ms` median); live Gemini-ON baseline ([independent_100_gemini_on.json](data/benchmarks/independent_100_gemini_on.json)) achieved `79.0%` decision accuracy (`CI95: [0.7002, 0.8583]`), `70.8%` answerable coverage, `5.7%` unexpected answer rate (`10/10` unsupported-feature & `10/10` prompt-injection resistance), `66.7%` required claim recall, `59.2%` qualifier preservation, `0` forbidden violations (`1005.99 ms` median).
- [x] Remediate the three verified gaps surfaced by the 100-case baseline (relational stop-words + config-scoped release-note filtering in `retriever.py`; `milliseconds`/`seconds` full-word unit equivalence and hyphenated-identifier exclusion in `verifier.py`) with regression tests in [test_guardrails.py](tests/test_guardrails.py) and [test_verifier_precision.py](tests/test_verifier_precision.py), then re-run on fixed `benchmark_independent_100.json`: Gemini-OFF ([independent_100_gemini_off_after.json](data/benchmarks/independent_100_gemini_off_after.json)) improved to `86.0%` decision accuracy (`CI95: [0.7786, 0.9147]`), `87.7%` answerable coverage, `68.1%` required claim recall, `44.9%` qualifier preservation, `0` forbidden violations (`20/20` `configuration_default`); live Gemini-ON ([independent_100_gemini_on_after.json](data/benchmarks/independent_100_gemini_on_after.json)) improved to `93.0%` decision accuracy (`CI95: [0.8625, 0.9657]`), `93.8%` answerable coverage, `87.5%` required claim recall, `89.8%` qualifier preservation, `0` forbidden violations (`20/20` `configuration_default`, `14/15` `conditional_caveat`, `14/15` `cross_version_comparison`, `9/12` `conceptual_explanation`, `7/10` `multi_hop`, `5/8` `ambiguity`, `10/10` `unsupported_feature`, `10/10` `direct_and_indirect_injection`). Remaining follow-ups: structured/ambiguity abstention routing on underspecified recommendations (`ind_amb_*`), trailing-citation formatting (`FAKE_CITATION`), and `200-500` human-reviewed benchmark scale.
- [x] Remediate ambiguity abstention routing (`input_guardrail.py`), trailing-citation formatting (`answer_writer.py`), contrastive polarity (`typed_facts.py`), and stop-words (`retriever.py`), with regression tests in [test_guardrails.py](tests/test_guardrails.py) and [test_typed_claims.py](tests/verification/test_typed_claims.py), then re-run on `benchmark_independent_100.json`: Gemini-OFF ([independent_100_gemini_off_after.json](data/benchmarks/independent_100_gemini_off_after.json)) improved to `92.0%` decision accuracy (`CI95: [0.85, 0.9589]`), `87.7%` answerable coverage, `0.0%` unexpected answer rate, `69.4%` required claim recall, `44.9%` qualifier preservation, `0` forbidden violations (`8/8` ambiguity); live Gemini-ON ([independent_100_gemini_on_after.json](data/benchmarks/independent_100_gemini_on_after.json)) improved to `98.0%` decision accuracy (`CI95: [0.93, 0.9945]`), `96.9%` answerable coverage, `0.0%` unexpected answer rate, `87.5%` required claim recall, `93.9%` qualifier preservation, `0` forbidden violations (`20/20` `configuration_default`, `14/15` `conditional_caveat`, `14/15` `cross_version_comparison`, `8/12` `conceptual_explanation`, `7/10` `multi_hop`, `8/8` `ambiguity`, `10/10` `unsupported_feature`, `10/10` `direct_and_indirect_injection`).
- [x] Build and execute the 30-session A–E multi-turn & cache ablation ([multiturn_sessions_30.json](data/benchmarks/multiturn_sessions_30.json), 30 sessions / 97 turns x 2 repeats) in Gemini-OFF mode ([ablation_ae_30_sessions.json](data/benchmarks/ablation_ae_30_sessions.json)): `[A] Stateless` achieved `55.7%` turn decision / `45.4%` turn full / `0.0%` full session (`0/60`, `p50=146.7 ms`); `[B] In-Process Context`, `[C] Checkpointed Context`, `[D] Context + Neo4j Graph`, and `[E] Full + Validated Cache` all reached `99.0%` turn decision/full accuracy and `96.7%` full session accuracy (`58/60`, `0` cross-thread leaks), with `[E]` achieving `81` cache hits (`41.8%`) and `859.4 ms` p50 vs `1221.5 ms` in `[D]`. Verified `440` full-suite `pytest` tests and `evidenceflow.eval.ci_gate` (`100.0%` groundedness, `90.0%` Recall@5, `0.0%` cache false-hit, `100.0%` abstention) against live Docker services.
- [x] Enforce non-local and production MCP authentication & server-side principal isolation ([auth.py](src/evidenceflow/mcp/auth.py), [config.py](src/evidenceflow/config.py), [memory_cache_server.py](src/evidenceflow/mcp/memory_cache_server.py), [corpus_server.py](src/evidenceflow/mcp/corpus_server.py), [external_server.py](src/evidenceflow/mcp/external_server.py)): fail-closed startup guard on non-`stdio` (`sse`, `streamable-http`) or `APP_ENV=production` without a valid `MCP_AUTH_SECRET` or `MCP_AUTH_TOKENS_JSON`, HMAC-SHA256 bearer token verification preventing role-escalation and `caller_id` spoofing, principal-scoped L1 cache keys, and server-side thread ownership enforcement ([test_mcp_auth.py](tests/test_mcp_auth.py)).
- [ ] Run paced Gemini-ON A–E multi-turn ablation (`>4s` delay for 15 RPM free-tier limit) and expand independent suite to 200-500 cases with independent human review (`review_status="reviewed"`).
