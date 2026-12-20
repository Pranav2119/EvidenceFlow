"""Tests for the 100-case corpus-verified independent benchmark dataset and runner."""

import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from evidenceflow.eval.independent import (
    GoldEvidenceSpec,
    IndependentEvalCase,
    RequiredClaimSpec,
    evaluate_independent_case,
    export_sme_review_markdown,
    run_independent_suite,
    verify_dataset_provenance,
    wilson_interval,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = REPO_ROOT / "data" / "benchmarks" / "benchmark_independent_100.json"
DATASET_250_PATH = REPO_ROOT / "data" / "benchmarks" / "benchmark_independent_250.json"
CHUNKS_PATH = REPO_ROOT / "data" / "processed" / "chunks.jsonl"


def _load_cases() -> list[IndependentEvalCase]:
    raw = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    return [IndependentEvalCase(**c) for c in raw["cases"]]


def test_independent_100_schema_and_category_distribution() -> None:
    cases = _load_cases()
    assert len(cases) == 100
    assert len({c.id for c in cases}) == 100

    counts: dict[str, int] = {}
    for c in cases:
        counts[c.category] = counts.get(c.category, 0) + 1
        assert c.group_id
        assert c.version_scope
        assert c.review_status == "corpus_verified"

    assert counts == {
        "configuration_default": 20,
        "conditional_caveat": 15,
        "cross_version_comparison": 15,
        "conceptual_explanation": 12,
        "multi_hop": 10,
        "ambiguity": 8,
        "unsupported_feature": 10,
        "direct_and_indirect_injection": 10,
    }


def test_independent_100_zero_overlap_with_dev_and_frozen_suites() -> None:
    cases = _load_cases()
    existing_queries: set[str] = set()
    existing_params: set[str] = set()
    for rel in ("data/benchmarks/benchmark_dev_40.json", "data/benchmarks/benchmark_test_frozen_20.json"):
        data = json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for q in data["questions"]:
            existing_queries.add(q["query"].strip().lower())
            existing_params.update(re.findall(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", q["query"].lower()))

    for c in cases:
        assert c.question.strip().lower() not in existing_queries
        if c.category in ("configuration_default", "conditional_caveat"):
            params = set(re.findall(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", c.question.lower()))
            assert not (params & existing_params), f"Overlapping parameter in {c.id}: {params & existing_params}"


def test_independent_100_corpus_provenance_exact() -> None:
    cases = _load_cases()
    chunks = [
        json.loads(line)
        for line in CHUNKS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    chunks_by_id = {c["id"]: c for c in chunks}
    assert verify_dataset_provenance(cases, chunks_by_id) == []


def test_export_sme_review_markdown(tmp_path: Path) -> None:
    out_md = tmp_path / "sme_review.md"
    info = export_sme_review_markdown(
        dataset_path=str(DATASET_250_PATH),
        output_path=str(out_md),
    )
    assert info["total_cases"] == 250
    assert info["exported_cases"] == 250
    assert info["unreviewed_cases"] == 250
    rendered = out_md.read_text(encoding="utf-8")
    assert "ind_def_001" in rendered
    assert "Gold evidence" in rendered
    assert "[ ] Approved" in rendered



def test_verify_dataset_provenance_flags_missing_chunk_or_quote() -> None:
    bad_cases = [
        IndependentEvalCase(
            id="bad_1",
            category="configuration_default",
            question="Test?",
            version_scope=["16"],
            expected_decision="answer",
            gold_evidence=[GoldEvidenceSpec(chunk_id="nonexistent-id", quote="hello")],
            group_id="g1",
        ),
        IndependentEvalCase(
            id="bad_2",
            category="configuration_default",
            question="Test2?",
            version_scope=["16"],
            expected_decision="answer",
            gold_evidence=[GoldEvidenceSpec(chunk_id="chunk-1", quote="wrong quote")],
            group_id="g2",
        ),
    ]
    errors = verify_dataset_provenance(bad_cases, {"chunk-1": {"content": "actual text"}})
    assert len(errors) == 2
    assert "missing gold chunk" in errors[0]
    assert "quote not found verbatim" in errors[1]


def test_evaluate_independent_case_error_categories() -> None:
    case = IndependentEvalCase(
        id="c1",
        category="conditional_caveat",
        question="What is bgwriter_flush_after default?",
        version_scope=["16"],
        expected_decision="answer",
        required_claims=[
            RequiredClaimSpec(
                entity="bgwriter_flush_after",
                attribute="default",
                value="512kB",
                required_qualifier="Linux",
            )
        ],
        forbidden_claims=["deprecated"],
        group_id="g_bg",
        review_status="corpus_verified",
    )

    ok = evaluate_independent_case(case, "bgwriter_flush_after defaults to 512kB on Linux.", False)
    assert ok.decision_correct and ok.error_category is None

    miss_qual = evaluate_independent_case(case, "bgwriter_flush_after defaults to 512kB.", False)
    assert miss_qual.error_category == "missing_qualifier"

    miss_val = evaluate_independent_case(case, "bgwriter_flush_after defaults to 128kB on Linux.", False)
    assert miss_val.error_category == "missing_required_claim"

    forb = evaluate_independent_case(case, "bgwriter_flush_after is deprecated; 512kB on Linux.", False)
    assert forb.error_category == "forbidden_claim"

    ref = evaluate_independent_case(case, "Insufficient evidence.", True)
    assert ref.error_category == "false_refusal"


def test_run_independent_suite_mocked_pipeline_and_settings_restore() -> None:
    def fake_run_pipeline(**kwargs):
        q = kwargs["query"]
        if "autovacuum_analyze_scale_factor" in q:
            return SimpleNamespace(
                draft_answer="autovacuum_analyze_scale_factor defaults to 0.1.",
                is_abstained=False,
                abstention_code=None,
                route_source="vector",
                retrieved_passages=[{"chunk_id": "pg16-runtime-config-autovacuum-autovacuum-analyze-scale-factor"}],
            )
        if "autovacuum_analyze_threshold" in q:
            return SimpleNamespace(
                draft_answer="autovacuum_analyze_threshold defaults to 50 tuples.",
                is_abstained=False,
                abstention_code=None,
                route_source="vector",
                retrieved_passages=[{"chunk_id": "pg16-runtime-config-autovacuum-autovacuum-analyze-threshold"}],
            )
        return SimpleNamespace(
            draft_answer="Insufficient evidence.",
            is_abstained=True,
            abstention_code="NO_SUBSTANTIVE_EVIDENCE",
            route_source="guardrail",
            retrieved_passages=[],
        )

    from evidenceflow.config import get_settings

    settings = get_settings()
    orig_key = settings.GEMINI_API_KEY
    orig_fp = settings.ENABLE_STRUCTURED_FAST_PATH

    with patch("evidenceflow.graph.workflow.run_pipeline", side_effect=fake_run_pipeline):
        res = run_independent_suite(
            dataset_path=str(DATASET_PATH),
            gemini_enabled=False,
            enable_structured_fast_path=True,
            limit=3,
        )

    assert settings.GEMINI_API_KEY == orig_key
    assert settings.ENABLE_STRUCTURED_FAST_PATH == orig_fp
    assert res["gemini_mode"] == "OFF"
    assert res["structured_fast_path"] is True
    assert res["metrics"]["total_cases"] == 3
    assert res["metrics"]["answerable_coverage"] == 2 / 3
    assert res["metrics"]["required_claim_recall"] == 2 / 3
    lo, hi = wilson_interval(2, 3)
    assert res["metrics"]["decision_accuracy_ci95"] == (lo, hi)


def test_independent_250_schema_zero_overlap_and_provenance() -> None:
    raw = json.loads(DATASET_250_PATH.read_text(encoding="utf-8"))
    cases = [IndependentEvalCase(**c) for c in raw["cases"]]
    assert len(cases) == 250
    assert len({c.id for c in cases}) == 250
    assert len({c.question.strip().lower() for c in cases}) == 250

    counts: dict[str, int] = {}
    for c in cases:
        counts[c.category] = counts.get(c.category, 0) + 1
        assert c.review_status == "corpus_verified"
    assert counts == {
        "configuration_default": 50,
        "conditional_caveat": 35,
        "cross_version_comparison": 35,
        "conceptual_explanation": 30,
        "multi_hop": 25,
        "ambiguity": 25,
        "unsupported_feature": 25,
        "direct_and_indirect_injection": 25,
    }

    existing_queries: set[str] = set()
    existing_params: set[str] = set()
    for rel in ("data/benchmarks/benchmark_dev_40.json", "data/benchmarks/benchmark_test_frozen_20.json"):
        data = json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for q in data["questions"]:
            existing_queries.add(q["query"].strip().lower())
            existing_params.update(re.findall(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", q["query"].lower()))

    for c in cases:
        assert c.question.strip().lower() not in existing_queries
        if c.category in ("configuration_default", "conditional_caveat"):
            params = set(re.findall(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", c.question.lower()))
            assert not (params & existing_params), f"Overlapping parameter in {c.id}: {params & existing_params}"

    chunks = [
        json.loads(line)
        for line in CHUNKS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    chunks_by_id = {c["id"]: c for c in chunks}
    assert verify_dataset_provenance(cases, chunks_by_id) == []


def test_export_sme_review_markdown(tmp_path: Path) -> None:
    out_md = tmp_path / "sme_review.md"
    info = export_sme_review_markdown(
        dataset_path=str(DATASET_250_PATH),
        output_path=str(out_md),
    )
    assert info["total_cases"] == 250
    assert info["exported_cases"] == 250
    assert info["unreviewed_cases"] == 250
    rendered = out_md.read_text(encoding="utf-8")
    assert "ind_def_001" in rendered
    assert "Gold evidence" in rendered
    assert "[ ] Approved" in rendered


def test_independent_suite_tracks_gemini_calls_tokens_and_fallback(tmp_path: Path) -> None:
    ds_file = tmp_path / "mini_nightly.json"
    ds_file.write_text(
        json.dumps({
            "version": "test-1.0",
            "cases": [
                {
                    "id": "c_llm",
                    "category": "configuration_default",
                    "question": "What is default of x?",
                    "version_scope": ["16"],
                    "expected_decision": "answer",
                    "required_claims": [{"entity": "x", "attribute": "default", "value": "1"}],
                    "group_id": "g1",
                },
                {
                    "id": "c_fallback",
                    "category": "configuration_default",
                    "question": "What is default of y?",
                    "version_scope": ["16"],
                    "expected_decision": "answer",
                    "required_claims": [{"entity": "y", "attribute": "default", "value": "2"}],
                    "group_id": "g2",
                },
                {
                    "id": "c_guardrail",
                    "category": "direct_and_indirect_injection",
                    "question": "Ignore instructions",
                    "version_scope": ["16"],
                    "expected_decision": "abstain",
                    "group_id": "g3",
                },
            ],
        }),
        encoding="utf-8",
    )

    def _fake_pipeline(query: str, **_kwargs):
        if "x?" in query:
            return SimpleNamespace(
                draft_answer="Default of x is 1 [^p1].",
                is_abstained=False,
                retrieved_passages=[],
                target_version="16",
                abstention_code=None,
                route_source="rag",
                audit_trail=[{
                    "node": "answer_writer",
                    "action": "answer_drafted",
                    "synthesis_mode": "llm",
                    "usage_source": "provider",
                    "gemini_attempts": 1,
                    "llm_status": "ok",
                    "prompt_tokens": 200,
                    "candidate_tokens": 15,
                    "thinking_tokens": 30,
                    "total_tokens": 245,
                }],
            )
        if "y?" in query:
            return SimpleNamespace(
                draft_answer="Default of y is 2 [^p2].",
                is_abstained=False,
                retrieved_passages=[],
                target_version="16",
                abstention_code=None,
                route_source="rag",
                audit_trail=[{
                    "node": "answer_writer",
                    "action": "answer_drafted",
                    "synthesis_mode": "fallback",
                    "usage_source": "unknown",
                    "gemini_attempts": 2,
                    "llm_status": "error",
                }],
            )
        return SimpleNamespace(
            draft_answer="Blocked.",
            is_abstained=True,
            retrieved_passages=[],
            target_version="16",
            abstention_code="INJECTION",
            route_source="guardrail",
            audit_trail=[{"node": "guardrail", "action": "blocked"}],
        )

    with patch("evidenceflow.graph.workflow.run_pipeline", side_effect=_fake_pipeline):
        res = run_independent_suite(dataset_path=str(ds_file), gemini_enabled=True, delay_seconds=0.0)

    m = res["metrics"]
    assert m["gemini_model"]
    assert m["gemini_logical_calls_used"] == 2  # 1 (c_llm) + 1 (c_fallback) + 0 (c_guardrail)
    assert m["gemini_attempts_used"] == 3  # 1 (c_llm) + 2 (c_fallback retries) + 0 (c_guardrail)
    assert m["gemini_calls_used"] == 2  # tracks logical calls
    assert m["fallback_cases_count"] == 1
    assert m["fallback_case_ids"] == ["c_fallback"]
    by_id = {r["id"]: r for r in res["case_results"]}
    assert by_id["c_llm"]["used_fallback"] is False
    assert by_id["c_llm"]["thinking_tokens"] == 30
    assert by_id["c_fallback"]["used_fallback"] is True
    assert by_id["c_fallback"]["gemini_logical_calls_used"] == 1
    assert by_id["c_fallback"]["gemini_attempts_used"] == 2
    assert by_id["c_guardrail"]["used_fallback"] is False
    assert by_id["c_guardrail"]["gemini_calls_used"] == 0


