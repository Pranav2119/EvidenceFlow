"""
test_adaptive_routing.py: Tests for intent classification, structured fast-path routing,
cross-version comparison completeness, and manifest hash validation.
"""

from evidenceflow.graph.router import classify_intent, route_structured_fast_path
from evidenceflow.ingestion.extract_facts import extract_facts_from_chunk
from evidenceflow.ingestion.manifest import build_manifest_from_chunks
from evidenceflow.storage.fact_repository import InMemoryFactRepository


def _build_fixture():
    c14 = {
        "id": "pg14-runtime-config-resource-synth-dirty",
        "version": "14",
        "doc_name": "runtime-config-resource.html",
        "title": "synth_dirty ( integer )",
        "content": "Parameter: synth_dirty ( integer )\n\nThe default value is 20.",
    }
    c16 = {
        "id": "pg16-runtime-config-resource-synth-dirty",
        "version": "16",
        "doc_name": "runtime-config-resource.html",
        "title": "synth_dirty ( integer )",
        "content": "Parameter: synth_dirty ( integer )\n\nThe default value is 0.",
    }
    manifest = build_manifest_from_chunks([c14, c16], corpus_revision="rev-1")
    facts = (
        extract_facts_from_chunk(c14, corpus_revision="rev-1", default_review_status="approved")
        + extract_facts_from_chunk(c16, corpus_revision="rev-1", default_review_status="approved")
    )
    repo = InMemoryFactRepository(facts)
    return manifest, repo


def test_intent_classification_separates_exact_compare_and_explanation():
    assert classify_intent("What is the default of work_mem in PG16?", ["16"]) == "exact_fact"
    assert classify_intent("Compare work_mem in PG14 and PG16?", ["14", "16"]) == "comparison"
    assert classify_intent("Why does work_mem interact with sort performance?", ["16"]) == "explanation"


def test_structured_fast_path_serves_exact_fact_and_preserves_multi_facts():
    manifest, repo = _build_fixture()
    res = route_structured_fast_path(
        query="What is the default of synth_dirty in PostgreSQL 16?",
        parameter_name="synth_dirty",
        target_versions=["16"],
        corpus_revision="rev-1",
        fact_repo=repo,
        manifest=manifest,
    )
    assert res is not None and res.candidate is not None
    assert res.candidate.source == "structured"
    assert "0" in res.candidate.answer
    assert "[^pg16-runtime-config-resource-synth-dirty]" in res.candidate.answer


def test_comparison_route_requires_all_versions_and_never_extrapolates():
    manifest, repo = _build_fixture()
    res = route_structured_fast_path(
        query="Compare default of synth_dirty in 14 and 16",
        parameter_name="synth_dirty",
        target_versions=["14", "16"],
        corpus_revision="rev-1",
        fact_repo=repo,
        manifest=manifest,
    )
    assert res is not None and res.candidate is not None
    assert res.candidate.source == "compare"
    assert "pg14-runtime-config-resource-synth-dirty" in res.candidate.answer
    assert "pg16-runtime-config-resource-synth-dirty" in res.candidate.answer

    # If PG15 is missing, must return None to fall back to RAG/abstention (never borrow PG14/16)
    res_missing = route_structured_fast_path(
        query="Compare default of synth_dirty in 15 and 16",
        parameter_name="synth_dirty",
        target_versions=["15", "16"],
        corpus_revision="rev-1",
        fact_repo=repo,
        manifest=manifest,
    )
    assert res_missing is None


def test_structured_fast_path_rejects_stale_manifest_hash():
    manifest, repo = _build_fixture()
    # Replace manifest entry with a different hash to simulate corpus update
    manifest.entries["pg16-runtime-config-resource-synth-dirty"].sha256 = "stale-or-different-hash"
    res = route_structured_fast_path(
        query="What is the default of synth_dirty in PostgreSQL 16?",
        parameter_name="synth_dirty",
        target_versions=["16"],
        corpus_revision="rev-1",
        fact_repo=repo,
        manifest=manifest,
    )
    assert res is None


def test_compiled_graph_structured_fast_path_bypasses_rag_and_verifies(monkeypatch):
    from unittest.mock import MagicMock, patch
    from evidenceflow.config import get_settings
    from evidenceflow.graph.workflow import create_evidenceflow_graph, set_fact_repository
    from evidenceflow.state import EvidenceFlowState

    manifest, repo = _build_fixture()
    settings = get_settings()
    monkeypatch.setattr(settings, "ENABLE_STRUCTURED_FAST_PATH", True)
    set_fact_repository(repo, corpus_revision="rev-1", manifest=manifest)

    fake_qdrant = MagicMock()
    fake_qdrant.get_passage.return_value = {
        "chunk_id": "pg16-runtime-config-resource-synth-dirty",
        "version": "16",
        "doc_name": "runtime-config-resource.html",
        "section": "Resource Consumption",
        "title": "synth_dirty ( integer )",
        "content": "Parameter: synth_dirty ( integer )\n\nThe default value is 0.",
        "sha256": manifest.entries["pg16-runtime-config-resource-synth-dirty"].sha256,
    }
    try:
        with patch("evidenceflow.graph.workflow.get_evidence_qdrant_client", return_value=fake_qdrant):
            app = create_evidenceflow_graph(
                enable_audit=False,
                enable_memory=False,
                enable_cache=False,
                enable_structured_fast_path=True,
            )
            final_state = app.invoke(
                EvidenceFlowState(query="What is the default of synth_dirty in PostgreSQL 16?")
            )
        assert final_state["route_source"] == "structured"
        assert final_state["l1_passed"] is True
        assert final_state["is_abstained"] is False
        assert "0" in final_state["draft_answer"]
        nodes_executed = [a.get("node") for a in final_state["audit_trail"]]
        assert "structured_router" in nodes_executed
        assert "verifier" in nodes_executed
        assert "answer_writer" not in nodes_executed
    finally:
        set_fact_repository(None)
