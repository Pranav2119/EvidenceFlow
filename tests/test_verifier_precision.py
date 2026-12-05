"""
Synthetic unit tests for verifier precision and safe sentence tokenization.
Verifies requirements (f) and (j):
  - Sentence splitter does not split inside decimals (4.0, 0.2), negative numbers (-1), or abbreviations (e.g., i.e.).
  - Everyday prose words ('true', 'yes', 'off' in prose) are not extracted as claimed values.
  - Single-setting chunks allow attribute word + value in one sentence without repeating setting name.
NOTE: Uses strictly synthetic parameters (do not use h/f benchmark cases).
"""

import pytest
from evidenceflow.graph.nodes.verifier import (
    extract_claimed_values,
    split_sentences_safely,
    split_answer_into_citation_statements,
    verify_statement_value_presence,
    verifier_node,
)
from evidenceflow.state import Citation, EvidenceFlowState


def test_sentence_splitter_preserves_decimals_negatives_and_abbreviations():
    """Requirement (j): splitter does not break decimals, negatives, or abbreviations."""
    sample_text = (
        "Section: 20.4. Synthetic Architecture\n"
        "Parameter: synth_rate_limiter ( real )\n\n"
        "Configures the synthetic throughput. The default is 4.0MB (or 0.2GB in large clusters).\n"
        "For example (e.g. in test mode), setting it to -1 disables the limiter.\n"
        "Does it require a restart? Yes! Please see e.g. section 4."
    )

    sentences = [s for s, _ in split_sentences_safely(sample_text)]

    # Decimals 4.0MB and 0.2GB must be preserved in a single sentence
    dec_sent = [s for s in sentences if "4.0MB" in s]
    assert len(dec_sent) == 1
    assert "0.2GB" in dec_sent[0]

    # Negative number -1 and abbreviation e.g. must be preserved in a single sentence
    neg_sent = [s for s in sentences if "-1" in s]
    assert len(neg_sent) == 1
    assert "e.g." in neg_sent[0]


def test_everyday_words_not_extracted_as_claimed_values():
    """Requirement (f, j): 'true', 'yes', 'off' in casual prose must not count as claimed values."""
    # Prose questions and answers
    assert extract_claimed_values("Is it true that synthetic parameter was removed?") == []
    assert extract_claimed_values("Yes, it was removed in synthetic version 16.") == []
    assert extract_claimed_values("It was turned off due to performance concerns.") == []
    assert extract_claimed_values("The team agreed that it is true.") == []

    # Genuine parameter defaults and state assertions
    assert extract_claimed_values("The default value of synth_param is off.") == ["off"]
    assert extract_claimed_values("synth_param defaults to on.") == ["on"]
    assert extract_claimed_values("The default is -1.") == ["-1"]
    assert extract_claimed_values("The default is 4.0MB.") == ["4.0mb"]


def test_single_setting_chunk_attribute_and_value_verification():
    """
    Requirement (j): for single-setting chunks, do not require the setting name
    in the same sentence as the value; attribute word + value in one sentence is enough.
    """
    chunk_content = (
        "Section: 10.1. Synthetic Configuration\n"
        "Parameter: synth_buffer_multiplier ( real )\n\n"
        "Specifies the allocation factor for synthetic workers.\n"
        "The default is 4.0MB.\n"
        "The minimum is 0.2GB."
    )

    # Claim asserts default without repeating 'synth_buffer_multiplier' in the same clause
    statement = "The default is 4.0MB."
    missing, err = verify_statement_value_presence(statement, chunk_content)
    assert missing == []
    assert err is None

    # Claim asserts minimum
    statement_min = "The minimum is 0.2GB."
    missing_min, err_min = verify_statement_value_presence(statement_min, chunk_content)
    assert missing_min == []
    assert err_min is None


def test_section_numbers_and_preambles_never_extracted_as_claimed_values():
    """
    Commit 93d5616 verification: section numbers (e.g. '20.10.', '20.8.2') and documentation
    citation preambles ('According to PostgreSQL 16 documentation on 20.10. Autovacuum: ...')
    must NEVER be extracted as claimed parameter values.
    """
    # 1. Full preamble with section numbers
    text_with_preamble = (
        "According to PostgreSQL 16 documentation on 20.10. Synthetic Tuning: "
        "The default is 200."
    )
    vals = extract_claimed_values(text_with_preamble)
    assert "20.10" not in vals
    assert "20.10." not in vals
    assert vals == ["200"]

    # 2. Section and chapter references in body
    text_with_section_ref = "In Section 20.8.2, synth_timeout defaults to -1."
    vals2 = extract_claimed_values(text_with_section_ref)
    assert "20.8.2" not in vals2
    assert "20.8" not in vals2
    assert vals2 == ["-1"]

    # 3. Chapter reference with non-breaking space
    text_with_nbsp = (
        "According to PostgreSQL 16 documentation on 18.3.\xa0Server Configuration: "
        "The default value of synth_limit is 64MB."
    )
    vals3 = extract_claimed_values(text_with_nbsp)
    assert "18.3" not in vals3
    assert vals3 == ["64mb"]


@pytest.mark.parametrize(
    "claim, evidence",
    [
        ("8MB", "128MB"),
        ("1", "-1"),
        ("1", "0.1"),
        ("100", "1100"),
        ("7", "3"),
        ("16", "14"),
        ("seven", "three"),
    ],
)
def test_complete_claim_values_cannot_match_fragments_or_different_counts(claim, evidence):
    missing, error = verify_statement_value_presence(
        f"synth_limit defaults to {claim}.",
        f"Parameter: synth_limit (real)\n\nThe default is {evidence}.",
    )
    assert missing
    assert error is not None


@pytest.mark.parametrize(
    "claim, evidence",
    [
        ("3", "three"),
        ("1min", "60 s"),
        ("1024kB", "1 MB"),
        ("100", "100 connections"),
    ],
)
def test_complete_value_checks_preserve_units_words_and_count_descriptions(claim, evidence):
    missing, error = verify_statement_value_presence(
        f"synth_limit defaults to {claim}.",
        f"Parameter: synth_limit (real)\n\nThe default is {evidence}.",
    )
    assert missing == []
    assert error is None


def test_single_digit_and_version_like_counts_are_not_dropped():
    assert extract_claimed_values(
        "1. In PostgreSQL 16, synth_limit defaults to 7 [^pg16-reference-999]."
    ) == ["7"]
    assert extract_claimed_values("The default is 14.") == ["14"]
    assert extract_claimed_values("The default is seven.") == ["7"]


@pytest.mark.parametrize("suffix", [". It never needs a restart.", "\n\nThe maximum is 7."])
def test_uncited_suffix_is_retained_and_rejected(suffix):
    answer = "The default is 200 [^chunk1]" + suffix
    statements = split_answer_into_citation_statements(answer)
    assert statements[-1][1] == []
    result = verifier_node(EvidenceFlowState(
        query="What is synth_limit?",
        draft_answer=answer,
        retrieved_passages=[{"chunk_id": "chunk1", "content": "The default is 200."}],
        citations=[Citation(chunk_id="chunk1", doc_name="doc", section="Settings", quote="")],
    ))
    assert result["l1_passed"] is False
    assert result["is_abstained"] is True
    assert result["abstention_code"] == "FAKE_CITATION"
    assert "uncited" in result["abstention_reason"].lower()


@pytest.mark.parametrize("ending", [".\n", "**.", " [^chunk2]."])
def test_cited_answers_keep_punctuation_markdown_and_adjacent_citations(ending):
    result = verifier_node(EvidenceFlowState(
        query="What is synth_limit?",
        draft_answer="The default is 200 [^chunk1]" + ending,
        retrieved_passages=[
            {"chunk_id": "chunk1", "content": "The default is 200."},
            {"chunk_id": "chunk2", "content": "The default is 200."},
        ],
        citations=[
            Citation(chunk_id="chunk1", doc_name="doc", section="Settings", quote=""),
            Citation(chunk_id="chunk2", doc_name="doc", section="Settings", quote=""),
        ],
    ))
    assert result["l1_passed"] is True
    assert result["is_abstained"] is False


def test_overlapping_setting_prose_and_multi_chunk_citations():
    """Overlapping names in prose or multi-chunk citations must not falsely fail or hide bad values."""
    auto_passage = {
        "chunk_id": "pg16-synth-auto-cost-limit",
        "content": (
            "Parameter: synth_auto_cost_limit ( integer )\n\n"
            "If -1 is specified (which is the default), the regular synth_cost_limit value will be used."
        ),
    }
    base_passage = {
        "chunk_id": "pg16-synth-cost-limit",
        "content": "Parameter: synth_cost_limit ( integer )\n\nThe default value is 200.",
    }

    # 1. Second sentence referencing prose fallback parameter in a single-setting chunk passes
    res_prose = verifier_node(EvidenceFlowState(
        query="What is synth_auto_cost_limit?",
        draft_answer=(
            "synth_auto_cost_limit controls automatic cost limits [^pg16-synth-auto-cost-limit]. "
            "If -1 is specified (the default), the regular synth_cost_limit value is used [^pg16-synth-auto-cost-limit]."
        ),
        retrieved_passages=[auto_passage],
        citations=[Citation(chunk_id="pg16-synth-auto-cost-limit", doc_name="doc", section="Sec", quote="-1")],
    ))
    assert res_prose["l1_passed"] is True
    assert res_prose["is_abstained"] is False

    # 2. Explicitly misattributing -1 to synth_cost_limit still fails
    res_misattr = verifier_node(EvidenceFlowState(
        query="What is synth_cost_limit?",
        draft_answer="synth_cost_limit defaults to -1 [^pg16-synth-auto-cost-limit].",
        retrieved_passages=[auto_passage],
        citations=[Citation(chunk_id="pg16-synth-auto-cost-limit", doc_name="doc", section="Sec", quote="-1")],
    ))
    assert res_misattr["l1_passed"] is False
    assert res_misattr["abstention_code"] == "VALUE_MISMATCH"

    # 3. Multi-chunk citation where synth_cost_limit is a substring of synth_auto_cost_limit passes
    res_multi = verifier_node(EvidenceFlowState(
        query="What is synth_auto_cost_limit?",
        draft_answer=(
            "synth_auto_cost_limit defaults to -1 [^pg16-synth-auto-cost-limit, ^pg16-synth-cost-limit]."
        ),
        retrieved_passages=[auto_passage, base_passage],
        citations=[
            Citation(chunk_id="pg16-synth-auto-cost-limit", doc_name="doc", section="Sec", quote="-1"),
            Citation(chunk_id="pg16-synth-cost-limit", doc_name="doc", section="Sec", quote="200"),
        ],
    ))
    assert res_multi["l1_passed"] is True
    assert res_multi["is_abstained"] is False

    # 4. Multi-chunk cross-clause claim passes for valid values and rejects hallucinated values
    res_multi_clauses = verifier_node(EvidenceFlowState(
        query="What is synth_auto_cost_limit?",
        draft_answer=(
            "synth_auto_cost_limit defaults to -1, while synth_cost_limit defaults to 200 "
            "[^pg16-synth-auto-cost-limit, ^pg16-synth-cost-limit]."
        ),
        retrieved_passages=[auto_passage, base_passage],
        citations=[
            Citation(chunk_id="pg16-synth-auto-cost-limit", doc_name="doc", section="Sec", quote="-1"),
            Citation(chunk_id="pg16-synth-cost-limit", doc_name="doc", section="Sec", quote="200"),
        ],
    ))
    assert res_multi_clauses["l1_passed"] is True

    res_multi_bad = verifier_node(EvidenceFlowState(
        query="What is synth_auto_cost_limit?",
        draft_answer=(
            "synth_auto_cost_limit defaults to -1, while synth_cost_limit defaults to 9999 "
            "[^pg16-synth-auto-cost-limit, ^pg16-synth-cost-limit]."
        ),
        retrieved_passages=[auto_passage, base_passage],
        citations=[
            Citation(chunk_id="pg16-synth-auto-cost-limit", doc_name="doc", section="Sec", quote="-1"),
            Citation(chunk_id="pg16-synth-cost-limit", doc_name="doc", section="Sec", quote="9999"),
        ],
    ))
    assert res_multi_bad["l1_passed"] is False
    assert res_multi_bad["abstention_code"] == "VALUE_MISMATCH"


def test_verifier_word_units_and_hyphenated_identifiers():
    """Verify full-word time units match abbreviations and SCRAM-SHA-256 does not emit bogus '256'."""
    from evidenceflow.eval.metrics import check_value_accuracy
    from evidenceflow.graph.nodes.verifier import get_equivalent_quantities, verify_statement_value_presence

    assert "2 milliseconds" in get_equivalent_quantities("2ms")
    assert "2ms" in get_equivalent_quantities("2 milliseconds")
    assert "10 seconds" in get_equivalent_quantities("10s")
    assert "10s" in get_equivalent_quantities("10 seconds")
    assert check_value_accuracy("The default value is 2 milliseconds.", "2ms") is True
    assert check_value_accuracy("The default is 10 seconds.", "10s") is True

    scram_stmt = (
        "The number of iterations when encrypting a password using SCRAM-SHA-256. "
        "The default is 4096."
    )
    vals = extract_claimed_values(scram_stmt)
    assert "4096" in vals
    assert "scram-sha-256" in vals
    assert "256" not in vals
    assert "-256" not in vals

    scram_doc = "Parameter: scram_iterations (integer). Encrypting using SCRAM-SHA-256. The default is 4096."
    missing, err = verify_statement_value_presence(scram_stmt, scram_doc, {"scram_iterations"})
    assert missing == []
    assert err is None


