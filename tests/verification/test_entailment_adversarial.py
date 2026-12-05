"""
test_entailment_adversarial.py: Adversarial tests for batched L2 semantic entailment,
per-citation isolation, fail-closed timeout/malformed handling, and threshold calibration.
"""

from decimal import Decimal
import time
from unittest.mock import MagicMock, patch

from evidenceflow.graph.nodes.judge import evaluate_l2_deterministic, l2_judge_node
from evidenceflow.state import Citation, EvidenceFlowState
from evidenceflow.verification.contracts import Claim, EvidenceRef
from evidenceflow.verification.entailment import (
    EntailmentResult,
    RuleBasedEntailmentProvider,
    calibrate_threshold,
    decide_fail_closed,
    evaluate_entailment_batch,
)


def _sample_claim(claim_id: str = "c1", chunk_id: str = "pg16-c1", text: str = "synth_mem defaults to 128MB."):
    return Claim(
        claim_id=claim_id,
        text=text,
        entity="synth_mem",
        pg_version="16",
        attribute="default",
        value=Decimal("128"),
        unit="MB",
        evidence=[
            EvidenceRef(
                chunk_id=chunk_id,
                pg_version="16",
                content_hash="h1",
                start=0,
                end=45,
            )
        ],
    )


def test_entailment_evaluates_only_cited_passage_not_other_retrieved_chunks():
    """A claim citing chunk A must NOT pass by borrowing a value from uncited chunk B."""
    claim = _sample_claim(claim_id="c1", chunk_id="pg16-a")
    passages = [
        {"chunk_id": "pg16-a", "version": "16", "sha256": "h1", "content": "Parameter: synth_mem (integer)\nDefault is 8MB.  "},
        {"chunk_id": "pg16-b", "version": "16", "sha256": "h2", "content": "Parameter: synth_mem (integer)\nDefault is 128MB."},
    ]
    decision = evaluate_entailment_batch([claim], passages, provider=RuleBasedEntailmentProvider())
    assert decision.accepted is False
    assert decision.code == "L2_REJECTED"
    assert decision.failed_claim_ids == ["c1"]


def test_deterministic_judge_rejects_cross_passage_value_borrowing_and_polarity_flip():
    """evaluate_l2_deterministic must validate each claim against its own cited passage."""
    passages = [
        {"chunk_id": "pg16-a", "content": "Parameter: synth_mem (integer)\nThe default is 8MB. Requires a server restart."},
        {"chunk_id": "pg16-b", "content": "Parameter: other_mem (integer)\nThe default is 128MB."},
    ]
    res_borrow = evaluate_l2_deterministic(
        query="What is synth_mem?",
        draft_answer="synth_mem defaults to 128MB [^pg16-a].",
        passages=passages,
        citations=[{"chunk_id": "pg16-a"}],
    )
    assert res_borrow["verdict"] == "REJECTED"

    res_pol = evaluate_l2_deterministic(
        query="Does synth_mem require restart?",
        draft_answer="synth_mem can be changed without restart [^pg16-a].",
        passages=passages,
        citations=[{"chunk_id": "pg16-a"}],
    )
    assert res_pol["verdict"] == "REJECTED"


def test_entailment_fails_closed_on_timeout_exception_and_malformed_results():
    claim = _sample_claim()
    passages = [{"chunk_id": "pg16-c1", "version": "16", "sha256": "h1", "content": "Parameter: synth_mem (integer)\nDefault is 128MB."}]

    class SlowProvider:
        model_revision = "slow-test"
        def evaluate_batch(self, claims, passage_map, threshold=0.75):
            time.sleep(0.3)
            return []

    dec_timeout = evaluate_entailment_batch([claim], passages, provider=SlowProvider(), deadline_s=0.05)
    assert dec_timeout.accepted is False
    assert dec_timeout.results[0].error == "TIMEOUT"

    class BrokenProvider:
        model_revision = "broken-test"
        def evaluate_batch(self, claims, passage_map, threshold=0.75):
            raise RuntimeError("boom")

    dec_err = evaluate_entailment_batch([claim], passages, provider=BrokenProvider())
    assert dec_err.accepted is False
    assert dec_err.results[0].error == "PROVIDER_ERROR"

    # Missing result for a claim must fail closed
    dec_missing = decide_fail_closed([claim], [])
    assert dec_missing.accepted is False
    assert dec_missing.failed_claim_ids == ["c1"]

    # Sub-threshold or neutral result must fail closed
    dec_neutral = decide_fail_closed(
        [claim],
        [EntailmentResult(claim_id="c1", label="neutral", score=0.70, rationale="uncertain")],
        threshold=0.75,
    )
    assert dec_neutral.accepted is False


def test_l2_judge_node_fails_closed_on_malformed_llm_json():
    state = EvidenceFlowState(
        query="Compare synth_a in 14 vs 16",
        target_version="16",
        prior_version="14",
        contradiction_detected=True,
        retrieved_passages=[{"chunk_id": "pg16-a", "content": "synth_a is 10.", "score": 0.8}],
        draft_answer="synth_a is 10 [^pg16-a].",
        citations=[Citation(chunk_id="pg16-a", doc_name="d", section="s", quote="10", is_verified=True)],
        l1_passed=True,
    )
    mock_resp = MagicMock()
    mock_resp.text = "not valid json {{"
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = mock_resp

    with patch("evidenceflow.graph.nodes.judge.get_gemini_judge_client", return_value=mock_client):
        updates = l2_judge_node(state)

    assert updates["l2_verdict"] == "REJECTED"
    assert updates["l2_passed"] is False
    assert updates["is_abstained"] is True
    assert updates["abstention_code"] == "L2_REJECTED"


def test_calibrate_threshold_minimizes_false_acceptance_with_coverage_floor():
    samples = [
        (0.95, True),
        (0.90, True),
        (0.82, True),
        (0.60, True),
        (0.85, False),
        (0.72, False),
        (0.40, False),
    ]
    cal = calibrate_threshold(samples, min_supported_coverage=0.75)
    assert cal["supported_coverage"] >= 0.75
    assert cal["threshold"] >= 0.80
    assert cal["false_acceptance_rate"] <= 0.5
