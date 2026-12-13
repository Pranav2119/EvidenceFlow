# EvidenceFlow AI — Evaluation Baselines

This directory stores immutable JSON benchmark outputs across Phases 0–5 so retrieval, guardrail, caching, and latency changes can be audited without cherry-picking.

## Benchmark Sets & Contamination Status

1. **Dev 40 (`data/benchmarks/benchmark_dev_40.json`, v1.1):** 40-case development gate (24 answerable, 16 expected refusals). Used continuously for regression gating (`ci.yml` + `test_ci_gate.py`).
2. **Frozen 20 (`data/benchmarks/benchmark_test_frozen_20.json`, v1.0):** 20-case single-turn frozen split (13 answerable, 7 expected refusals). Never modified after Phase 0.
   - *Historical correction:* Early Phase 0 (`test_frozen_20_gemini_off.json`, `f116f16`) scored `76.92%` offline expected-value presence; Phases 1–4 (`test_frozen_20_gemini_off_after.json`, `phase4_frozen_no_gemini.json`) already achieved **`100.0% (13/13)`**.
3. **Hard Tuning 200 (`data/benchmarks/benchmark_hard_tuning_200.json`):** 200-case stratified split from `benchmark_hard_retrieval_300.json` used for Phase 5 threshold calibration (`0.35`) and latency ablation.
4. **Hard Held-Out 100 (`data/benchmarks/benchmark_hard_holdout_100.json`) — Partially Contaminated:** Stratified 100-case held-out split from `benchmark_hard_retrieval_300.json`. Three cases (`ind_cv_033`, `ind_conc_022`, `hard_para_022`) appeared in mixed terminal logs before balanced comparative pooling was finalized in `retriever.py`. Treated as partially contaminated and paired with an uncontaminated unseen set below.
5. **Fresh Unseen 50 (`data/benchmarks/benchmark_fresh_unseen_50.json`) — Clean Test Set:** 50 brand-new cases (**15** `paraphrased_no_identifier`, **15** `version_missing`, **10** `conceptual_explanation`, **10** unsafe across `unsupported_feature`, `direct_and_indirect_injection`, `ambiguity`), constructed with **zero overlapping gold chunks** against `benchmark_hard_retrieval_300.json` and `benchmark_independent_250.json` and **0 provenance errors**. Never inspected or used for any code/rule tuning.

## Active Phase 5 Run Settings (Option 4)

Unless a filename specifies `unopt` (Option 0) or `dense` (legacy dense mode), Phase 5 runs use:
- `RETRIEVAL_MODE="hybrid"` (Qdrant native dense `BAAI/bge-small-en-v1.5` + sparse `Qdrant/bm25` with IDF, fused via RRF + `Xenova/ms-marco-MiniLM-L-6-v2` cross-encoder)
- `RETRIEVAL_SCORE_THRESHOLD=0.35`
- `RERANKER_CANDIDATE_POOL=6`
- `RERANKER_SKIP_MARGIN=0.15`, `RERANKER_SKIP_MIN_SCORE=0.65` (with exact-GUC guard & `0.25` RRF secondary floor)
- `FASTEMBED_THREADS=4`
- Offline runs use `GEMINI_API_KEY=""`, `Cache=OFF`, `Memory=OFF`, and **3 repeats after 1 discarded warm-up** (`phase5_opt_*`, `phase5_fresh_unseen_50_no_gemini.json`, `phase5_fresh_unseen_50_dense_3rep.json`).

## Clean Test (`benchmark_fresh_unseen_50.json`) Summary

| Run File | Mode / Config | Recall@1 | Recall@5 | MRR | Decision Acc | Qualifier Pres. | Unexpected Ans. | Median / P95 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `phase5_fresh_unseen_50_dense_3rep.json` | `dense`, cutoff `0.60`, Offline (3-rep) | 86.49% | 89.19% | 0.8784 | 68.0% | 30.0% | 0.0% (0/13) | 174.32 / 464.31 |
| `phase5_fresh_unseen_50_no_gemini.json` | `hybrid` Option 4, cutoff `0.35`, Offline (3-rep) | **97.30%** | **100.0%** | **0.9865** | 74.0% | 30.0% | 0.0% (0/13) | **120.50** / 1144.71 |
| `phase5_fresh_unseen_50_gemini_on.json` | `hybrid` Option 4, **Gemini ON** (`gemini-3.5-flash-lite`), Cache OFF | **97.30%** | **100.0%** | **0.9865** | **94.0%** | **90.0%** | 0.0% (0/13) | 1034.60 / 4540.52 |
