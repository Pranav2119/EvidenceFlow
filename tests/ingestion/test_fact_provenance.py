"""
test_fact_provenance.py: Tests for corpus manifest integrity checks and source-bound fact extraction.
"""

from decimal import Decimal
import json
from pathlib import Path

from evidenceflow.ingestion.extract_facts import extract_facts_from_chunk
from evidenceflow.ingestion.manifest import (
    build_manifest_from_chunks,
    compute_canonical_passage_sha256,
    verify_manifest_consistency,
    verify_passage_integrity,
)
from evidenceflow.storage.fact_repository import InMemoryFactRepository


def test_manifest_detects_content_tampering_with_unchanged_stored_hash():
    content = "Parameter: synth_mem ( integer )\n\nThe default value is 128MB."
    chunk = {
        "id": "pg16-runtime-config-resource-synth-mem",
        "version": "16",
        "doc_name": "runtime-config-resource.html",
        "title": "synth_mem ( integer )",
        "content": content,
        "sha256": compute_canonical_passage_sha256(content),
    }
    manifest = build_manifest_from_chunks([chunk], corpus_revision="rev-test-1")
    assert verify_manifest_consistency([chunk], manifest) == []

    # Mutate content while leaving stored sha256 metadata untouched
    tampered = dict(chunk)
    tampered["content"] = "Parameter: synth_mem ( integer )\n\nThe default value is 256MB."
    ok, err = verify_passage_integrity(tampered, manifest=manifest)
    assert ok is False
    assert err is not None and "CONTENT_METADATA_MISMATCH" in err


def test_extract_facts_preserves_spans_sentinels_modality_and_skips_release_notes():
    cfg_content = (
        "Section: 20.4. Resource Consumption\n"
        "Parameter: synth_buffers ( integer )\n\n"
        "The default is typically 128MB, depending on kernel shared memory limits. "
        "This parameter can only be set at server start."
    )
    cfg_chunk = {
        "id": "pg16-runtime-config-resource-synth-buffers",
        "version": "16",
        "doc_name": "runtime-config-resource.html",
        "title": "synth_buffers ( integer )",
        "content": cfg_content,
    }
    facts = extract_facts_from_chunk(cfg_chunk, corpus_revision="rev-1", default_review_status="approved")
    assert len(facts) == 2

    default_fact = next(f for f in facts if f.attribute_type == "default")
    assert default_fact.parameter_name == "synth_buffers"
    assert default_fact.normalized_value == Decimal("128")
    assert default_fact.unit == "mb"
    assert default_fact.modality == "typical"
    assert default_fact.condition_text is not None
    assert "128MB" in cfg_content[default_fact.span_start : default_fact.span_end]

    behavior_fact = next(f for f in facts if f.attribute_type == "behavior")
    assert behavior_fact.raw_value == "requires_restart"

    # Release note chunk must never produce configuration facts
    rel_chunk = {
        "id": "pg16-release-16-abc123",
        "version": "16",
        "doc_name": "release-16.html",
        "title": "Remove synth_buffers",
        "content": "Remove parameter synth_buffers whose default was 128MB.",
    }
    assert extract_facts_from_chunk(rel_chunk, corpus_revision="rev-1") == []


def test_extract_facts_sentinel_and_repository_review_status_gating():
    content = (
        "Parameter: synth_wal_buffers ( integer )\n\n"
        "The default setting of -1 selects a size equal to 1/32nd of shared_buffers."
    )
    chunk = {
        "id": "pg14-runtime-config-wal-synth-wal-buffers",
        "version": "14",
        "doc_name": "runtime-config-wal.html",
        "title": "synth_wal_buffers ( integer )",
        "content": content,
    }
    pending = extract_facts_from_chunk(chunk, corpus_revision="rev-1", default_review_status="pending")
    assert len(pending) == 1
    assert pending[0].normalized_value == Decimal("-1")
    assert pending[0].modality == "sentinel"

    repo = InMemoryFactRepository(pending)
    # Pending facts must NOT be returned as approved
    assert repo.get_approved_facts("rev-1", "14", "synth_wal_buffers", "default") == []

    approved = pending[0].model_copy(update={"review_status": "approved"})
    repo.upsert_facts([approved])
    assert len(repo.get_approved_facts("rev-1", "14", "synth_wal_buffers", "default")) == 1
    # Must never leak across PostgreSQL versions
    assert repo.get_approved_facts("rev-1", "16", "synth_wal_buffers", "default") == []


def test_extract_facts_against_real_frozen_test_chunks():
    """Verify real chunks for t01, t03, t11 yield exact defaults with valid spans."""
    chunks_file = Path("data/processed/chunks.jsonl")
    target_ids = {
        "pg16-runtime-config-query-random-page-cost": ("random_page_cost", Decimal("4.0")),
        "pg15-runtime-config-query-default-statistics-target": ("default_statistics_target", Decimal("100")),
        "pg15-runtime-config-client-search-path": ("search_path", None),
    }
    found = {}
    with open(chunks_file, "r", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            if c["id"] in target_ids:
                found[c["id"]] = c

    assert len(found) == 3
    for cid, (param, expected_dec) in target_ids.items():
        facts = extract_facts_from_chunk(found[cid], corpus_revision="rev-real")
        defaults = [x for x in facts if x.attribute_type == "default"]
        assert defaults, f"Expected default fact for {cid}"
        assert defaults[0].parameter_name == param
        if expected_dec is not None:
            assert defaults[0].normalized_value == expected_dec
            assert defaults[0].raw_value == str(expected_dec)
        else:
            assert "public" in defaults[0].raw_value
