"""
test_fault_injection.py: Controlled fault-injection and independent evaluation tests.
Covers missing passage during verification, malformed/timeout LLM & verifier responses,
independent claim-level grading, and multi-turn session evaluation.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from evidenceflow.cache.admission import validate_citations_batched
from evidenceflow.cache.models import CachedCitation
from evidenceflow.cache.validator import InMemoryCorpusDatabase
from evidenceflow.eval.independent import (
    IndependentEvalCase,
    aggregate_independent_outcomes,
    evaluate_independent_case,
)
from evidenceflow.eval.multiturn import SessionFixture, TurnExpectation, evaluate_multiturn_sessions
from evidenceflow.graph.nodes.answer_writer import answer_writer_node
from evidenceflow.graph.nodes.verifier import verifier_node
from evidenceflow.state import Citation, EvidenceFlowState


def test_fault_gemini_failure_falls_back_safely_or_abstains():
    from evidenceflow.config import get_settings
    settings = get_settings()

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = TimeoutError("Gemini API timed out")

    state = EvidenceFlowState(
        query="What is the default of synth_timeout in PostgreSQL 16?",
        target_version="16",
        retrieved_passages=[
            {
                "chunk_id": "pg16-synth-timeout",
                "doc_name": "runtime-config-client.html",
                "section": "Client Defaults",
                "title": "synth_timeout ( integer )",
                "content": "Parameter: synth_timeout ( integer )\n\nThe default is 0.",
            }
        ],
    )
    with (
        patch.object(settings, "GEMINI_API_KEY", "valid-synthetic-test-key-123456"),
        patch("evidenceflow.graph.nodes.answer_writer._get_writer_client", return_value=mock_client),
        patch("evidenceflow.memory.corpus_settings.get_corpus_settings", return_value={"synth_timeout"}),
    ):
        res = answer_writer_node(state)

    assert res["synthesis_mode"] == "fallback"
    assert res["is_abstained"] is False
    assert "0" in res["draft_answer"]


def test_fault_passage_disappears_before_verification_and_cache_read():
    state = EvidenceFlowState(
        query="What is synth_mem?",
        target_version="16",
        draft_answer="synth_mem defaults to 128MB [^pg16-missing-chunk].",
        retrieved_passages=[],  # Passage vanished
        citations=[Citation(chunk_id="pg16-missing-chunk", doc_name="d", section="s", quote="128MB")],
    )
    v_res = verifier_node(state)
    assert v_res["l1_passed"] is False
    assert v_res["is_abstained"] is True
    assert v_res["abstention_code"] == "FAKE_CITATION"

    db = InMemoryCorpusDatabase({})
    ok, code, stale = validate_citations_batched(
        [CachedCitation(passage_id="pg16-missing-chunk", chunk_hash="h1")],
        db,
    )
    assert not ok and "PASSAGE_NOT_FOUND" in code and stale == ["pg16-missing-chunk"]


def test_independent_eval_suite_scoring_and_qualifiers():
    raw = json.loads(Path("data/benchmarks/benchmark_independent_sample.json").read_text(encoding="utf-8"))
    cases = [IndependentEvalCase(**c) for c in raw["cases"]]
    outcomes = [
        evaluate_independent_case(cases[0], "shared_buffers typically defaults to 128MB [^pg16-sb].", False),
        evaluate_independent_case(cases[1], "wal_buffers defaults to -1 (1/32nd of shared_buffers) [^pg14-wb].", False),
        evaluate_independent_case(cases[2], "Abstained", True),
        evaluate_independent_case(cases[3], "Abstained", True),
    ]
    agg = aggregate_independent_outcomes(outcomes)
    assert agg["decision_accuracy"] == 1.0
    assert agg["required_claim_recall"] == 1.0
    assert agg["qualifier_preservation"] == 1.0
    assert agg["forbidden_claim_violations"] == 0

    # Omitting required qualifier must be flagged
    bad_qual = evaluate_independent_case(cases[0], "shared_buffers is 128MB [^pg16-sb].", False)
    assert bad_qual.error_category == "missing_qualifier"


def test_multiturn_session_evaluation_passes_without_cross_thread_leakage():
    sessions = [
        SessionFixture(
            session_id="sess-1",
            turns=[
                TurnExpectation(query="What is work_mem in version 16?", expected_entities=["work_mem"], expected_versions=["16"]),
                TurnExpectation(query="What about version 14?", expected_entities=["work_mem"], expected_versions=["14"]),
                TurnExpectation(query="Forget earlier settings.", expect_reset=True),
            ],
        )
    ]
    report = evaluate_multiturn_sessions(sessions, known_settings={"work_mem", "shared_buffers"})
    assert report["full_session_accuracy"] == 1.0
    assert report["cross_thread_leaks"] == 0
