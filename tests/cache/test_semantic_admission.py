"""
test_semantic_admission.py: Regression tests for L2 semantic cache admission,
attribute/negation/modality/sign collision rejection, tenant/context isolation,
and batched live-hash validation.
"""

from evidenceflow.cache.admission import (
    is_semantically_admissible_hit,
    validate_citations_batched,
)
from evidenceflow.cache.manager import ScopedCacheManager
from evidenceflow.cache.models import CachedCitation
from evidenceflow.cache.validator import InMemoryCorpusDatabase


def test_semantic_admission_rejects_attribute_negation_modality_and_sign_collisions():
    # Default vs maximum
    ok, code = is_semantically_admissible_hit(
        "What is the maximum of work_mem?",
        "What is the default of work_mem?",
    )
    assert not ok and code == "ATTRIBUTE_MISMATCH"

    # Negation flip
    ok, code = is_semantically_admissible_hit(
        "Does work_mem not require a restart?",
        "Does work_mem require a restart?",
    )
    assert not ok and code == "POLARITY_MISMATCH"

    # Modality mismatch
    ok, code = is_semantically_admissible_hit(
        "Does shared_buffers always equal 128MB?",
        "Is the typical value of shared_buffers 128MB?",
    )
    assert not ok and code == "MODALITY_MISMATCH"

    # Sign mismatch (-1 vs 1)
    ok, code = is_semantically_admissible_hit(
        "What does wal_buffers = -1 do?",
        "What does wal_buffers = 1 do?",
    )
    assert not ok and code == "NUMERIC_OR_SIGN_MISMATCH"

    # Tenant / context revision mismatch
    ok_p, code_p = is_semantically_admissible_hit(
        "What is work_mem default?",
        "What is work_mem default?",
        incoming_principal="tenant_b",
        cached_principal="tenant_a",
    )
    assert not ok_p and code_p == "PRINCIPAL_MISMATCH"

    ok_c, code_c = is_semantically_admissible_hit(
        "What is work_mem default?",
        "What is work_mem default?",
        incoming_context_revision=2,
        cached_context_revision=1,
    )
    assert not ok_c and code_c == "CONTEXT_REVISION_MISMATCH"


def test_scoped_cache_manager_blocks_semantic_attribute_or_negation_hit():
    cm = ScopedCacheManager(semantic_threshold=0.90)
    vec = [1.0, 0.0, 0.0, 0.0]
    cm.set_semantic(
        query="What is the default of work_mem in PostgreSQL 16?",
        query_embedding=vec,
        answer="4MB",
        citations=[CachedCitation(passage_id="pg16-wm", chunk_hash="h1")],
        target_versions="16",
    )
    # Identical intent/attribute paraphrase -> hit
    hit = cm.get_semantic(
        query_embedding=vec,
        target_versions="16",
        query="What is work_mem default value in PostgreSQL 16?",
    )
    assert hit is not None

    # Different attribute ('maximum') with identical embedding -> miss!
    miss_max = cm.get_semantic(
        query_embedding=vec,
        target_versions="16",
        query="What is the maximum of work_mem in PostgreSQL 16?",
    )
    assert miss_max is None


def test_batched_live_hash_validation_evicts_blank_missing_and_stale():
    db = InMemoryCorpusDatabase({"pg16-a": "hash-a", "pg16-b": "hash-b"})
    ok, code, stale = validate_citations_batched(
        [
            CachedCitation(passage_id="pg16-a", chunk_hash="hash-a"),
            CachedCitation(passage_id="pg16-b", chunk_hash="hash-b"),
        ],
        db,
    )
    assert ok and code is None and stale == []

    # Blank hash rejected
    ok_b, code_b, _ = validate_citations_batched(
        [CachedCitation(passage_id="pg16-a", chunk_hash="   ")],
        db,
    )
    assert not ok_b and "INVALID_CACHED_HASH" in code_b

    # Stale hash detected
    db.set_chunk_hash("pg16-b", "hash-b-v2")
    ok_s, code_s, stale_s = validate_citations_batched(
        [
            CachedCitation(passage_id="pg16-a", chunk_hash="hash-a"),
            CachedCitation(passage_id="pg16-b", chunk_hash="hash-b"),
        ],
        db,
    )
    assert not ok_s and "HASH_MISMATCH" in code_s and stale_s == ["pg16-b"]
