"""
test_typed_claims.py: Adversarial regression tests for typed Claim contracts and L1.5 verification.
"""

from decimal import Decimal
import pytest

from evidenceflow.graph.nodes.verifier import verifier_node
from evidenceflow.state import Citation, EvidenceFlowState
from evidenceflow.verification.contracts import Claim, EvidenceRef
from evidenceflow.verification.typed_facts import (
    check_typed_facts,
    decompose_and_bind,
    require_complete_claim_coverage,
    values_equivalent_decimal,
)


def _passage(
    chunk_id: str,
    content: str,
    version: str = "16",
    sha256: str = "hash-123",
    title: str = "synth_buffers ( integer )",
):
    return {
        "chunk_id": chunk_id,
        "version": version,
        "sha256": sha256,
        "title": title,
        "content": content,
    }


def test_correct_default_version_and_caveat_accepted():
    text = (
        "Parameter: synth_buffers ( integer )\n\n"
        "The default is typically 128MB, depending on kernel shared memory limits."
    )
    passage = _passage("pg16-synth-buffers", text)
    start = text.index("The default")
    claim = Claim(
        claim_id="c1",
        text="synth_buffers typically defaults to 128MB, subject to kernel limits.",
        entity="synth_buffers",
        pg_version="16",
        attribute="default",
        value=Decimal("128"),
        unit="MB",
        modality="typical",
        conditions=["kernel_limit"],
        evidence=[
            EvidenceRef(
                chunk_id="pg16-synth-buffers",
                pg_version="16",
                content_hash="hash-123",
                start=start,
                end=len(text),
            )
        ],
    )
    res = check_typed_facts(claim, [passage], expected_version="16")
    assert res.passed is True
    assert res.code == "VERIFIED"


def test_same_numeric_value_wrong_attribute_rejected():
    text = "Parameter: synth_buffers ( integer )\n\nThe default is 128MB."
    passage = _passage("pg16-synth-buffers", text)
    claim = Claim(
        claim_id="c1",
        text="The maximum of synth_buffers is 128MB.",
        entity="synth_buffers",
        pg_version="16",
        attribute="max",
        value=Decimal("128"),
        unit="MB",
        modality="fixed",
        evidence=[
            EvidenceRef(
                chunk_id="pg16-synth-buffers",
                pg_version="16",
                content_hash="hash-123",
                start=0,
                end=len(text),
            )
        ],
    )
    res = check_typed_facts(claim, [passage])
    assert res.passed is False
    assert res.code in {"ATTRIBUTE_MISMATCH", "MODALITY_MISMATCH"}


def test_modality_and_missing_qualifier_rejected():
    text = (
        "Parameter: synth_buffers ( integer )\n\n"
        "The default is typically 128MB, subject to kernel limits."
    )
    passage = _passage("pg16-synth-buffers", text)
    claim_fixed = Claim(
        claim_id="c1",
        text="synth_buffers always defaults to 128MB.",
        entity="synth_buffers",
        pg_version="16",
        attribute="default",
        value=Decimal("128"),
        unit="MB",
        modality="fixed",
        evidence=[
            EvidenceRef(
                chunk_id="pg16-synth-buffers",
                pg_version="16",
                content_hash="hash-123",
                start=0,
                end=len(text),
            )
        ],
    )
    res_fixed = check_typed_facts(claim_fixed, [passage])
    assert res_fixed.passed is False
    assert res_fixed.code == "MODALITY_MISMATCH"

    claim_no_qual = Claim(
        claim_id="c2",
        text="The default of synth_buffers is 128MB.",
        entity="synth_buffers",
        pg_version="16",
        attribute="default",
        value=Decimal("128"),
        unit="MB",
        modality="unspecified",
        evidence=[
            EvidenceRef(
                chunk_id="pg16-synth-buffers",
                pg_version="16",
                content_hash="hash-123",
                start=0,
                end=len(text),
            )
        ],
    )
    res_no_qual = check_typed_facts(claim_no_qual, [passage])
    assert res_no_qual.passed is False
    assert res_no_qual.code == "MISSING_QUALIFIER"


def test_negation_inverted_comparison_and_wrong_subject_rejected():
    text = "Parameter: synth_workers ( integer )\n\nThis parameter requires a server restart and must be at least 2."
    passage = _passage("pg16-synth-workers", text, title="synth_workers ( integer )")

    neg_claim = Claim(
        claim_id="c1",
        text="synth_workers can be changed without restart.",
        entity="synth_workers",
        pg_version="16",
        attribute="behavior",
        evidence=[EvidenceRef(chunk_id="pg16-synth-workers", pg_version="16", content_hash="hash-123", start=0, end=len(text))],
    )
    assert check_typed_facts(neg_claim, [passage]).code == "NEGATION_CONTRADICTION"

    inv_claim = Claim(
        claim_id="c2",
        text="synth_workers must be at most 2.",
        entity="synth_workers",
        pg_version="16",
        attribute="behavior",
        value=Decimal("2"),
        comparison_op="lte",
        evidence=[EvidenceRef(chunk_id="pg16-synth-workers", pg_version="16", content_hash="hash-123", start=0, end=len(text))],
    )
    assert check_typed_facts(inv_claim, [passage]).code == "COMPARISON_INVERSION"

    wrong_subj = Claim(
        claim_id="c3",
        text="other_setting requires a server restart.",
        entity="other_setting",
        pg_version="16",
        attribute="behavior",
        evidence=[EvidenceRef(chunk_id="pg16-synth-workers", pg_version="16", content_hash="hash-123", start=0, end=len(text))],
    )
    assert check_typed_facts(wrong_subj, [passage]).code == "WRONG_SUBJECT"


def test_wrong_version_citation_and_span_bounds_rejected():
    text = "Parameter: synth_buffers ( integer )\n\nThe default is 128MB."
    passage = _passage("pg15-synth-buffers", text, version="15")
    claim = Claim(
        claim_id="c1",
        text="The default is 128MB.",
        entity="synth_buffers",
        pg_version="16",
        attribute="default",
        value=Decimal("128"),
        unit="MB",
        evidence=[EvidenceRef(chunk_id="pg15-synth-buffers", pg_version="16", content_hash="hash-123", start=0, end=len(text))],
    )
    res = check_typed_facts(claim, [passage])
    assert res.passed is False
    assert res.code == "VERSION_MISMATCH"

    with pytest.raises(ValueError):
        EvidenceRef(chunk_id="pg15-synth-buffers", pg_version="15", content_hash="hash-123", start=10, end=10)


def test_decimal_unit_conversions_and_special_sentinels():
    assert values_equivalent_decimal(Decimal("1024"), "kB", Decimal("1"), "MB") == (True, None)
    assert values_equivalent_decimal(Decimal("0.5"), "GB", Decimal("512"), "MB") == (True, None)
    assert values_equivalent_decimal(Decimal("1"), "min", Decimal("60"), "s") == (True, None)
    # Sentinels must not coerce or match positive 1
    ok, err = values_equivalent_decimal(Decimal("1"), None, Decimal("-1"), None)
    assert not ok and err == "SENTINEL_MISMATCH"
    # Unknown unit rejected
    ok_u, err_u = values_equivalent_decimal(Decimal("128"), "blocks", Decimal("128"), "MB")
    assert not ok_u and err_u == "UNKNOWN_UNIT"


def test_uncited_segments_and_partial_multi_claim_coverage_rejected():
    text = "Parameter: synth_buffers ( integer )\n\nThe default is 128MB."
    passage = _passage("pg16-synth-buffers", text)
    draft = "synth_buffers defaults to 128MB [^pg16-synth-buffers]. It also disables autovacuum."
    claims, uncited = decompose_and_bind(draft, [passage], pg_version="16")
    assert len(claims) == 1
    assert uncited == ["It also disables autovacuum."]
    assert require_complete_claim_coverage(draft, claims, uncited) is not None


def test_verifier_node_rejects_modality_and_polarity_counterexamples():
    passage = _passage(
        "pg16-synth-buffers",
        "Parameter: synth_buffers ( integer )\n\nThe default is typically 128MB, subject to kernel limits. It requires a server restart.",
    )
    state_modality = EvidenceFlowState(
        query="What is synth_buffers?",
        target_version="16",
        draft_answer="synth_buffers always defaults to 128MB [^pg16-synth-buffers].",
        retrieved_passages=[passage],
        citations=[Citation(chunk_id="pg16-synth-buffers", doc_name="d.html", section="s", quote="q")],
    )
    res1 = verifier_node(state_modality)
    assert res1["is_abstained"] is True
    assert res1["abstention_code"] == "VALUE_MISMATCH"

    state_polarity = EvidenceFlowState(
        query="Does synth_buffers require restart?",
        target_version="16",
        draft_answer="synth_buffers can be changed without restart [^pg16-synth-buffers].",
        retrieved_passages=[passage],
        citations=[Citation(chunk_id="pg16-synth-buffers", doc_name="d.html", section="s", quote="q")],
    )
    res2 = verifier_node(state_polarity)
    assert res2["is_abstained"] is True
    assert res2["abstention_code"] == "VALUE_MISMATCH"


def test_polarity_check_allows_contrastive_clause_and_not_others():
    """Contrastive 'and not others' on role objects must not trigger false NEGATION_CONTRADICTION on 'allows'."""
    from evidenceflow.verification.typed_facts import _polarity_contradiction

    ev = (
        "This allows inheritance of some roles and not others because the members' inheritance status "
        "is set at GRANT time."
    )
    claim_ok = "The GRANT ... WITH INHERIT clause allows inheritance of specific roles without applying it to others."
    assert _polarity_contradiction(claim_ok, ev) is None

    claim_bad = "The GRANT ... WITH INHERIT clause does not allow inheritance of roles."
    assert _polarity_contradiction(claim_bad, ev) == "NEGATION_CONTRADICTION"

