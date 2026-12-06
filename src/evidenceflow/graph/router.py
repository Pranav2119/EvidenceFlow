"""
router.py: Adaptive request routing between validated cache, reviewed structured fact templates,
cross-version per-version fact comparisons, and hybrid RAG / abstention paths.
"""

import re
from typing import Any, Dict, List, Literal, Optional, Sequence
from pydantic import BaseModel, Field

from evidenceflow.ingestion.manifest import CorpusManifest
from evidenceflow.storage.fact_repository import FactRepository
from evidenceflow.verification.contracts import PgVersion, TypedFactRecord

IntentType = Literal["exact_fact", "comparison", "explanation"]


class Candidate(BaseModel):
    """Typed candidate answer emitted by a route prior to unified verification."""

    source: Literal["cache", "structured", "compare", "llm", "offline"]
    answer: str
    cited_facts: List[TypedFactRecord] = Field(default_factory=list)
    citation_ids: List[str] = Field(default_factory=list)
    intent: IntentType


class Abstain(BaseModel):
    """Explicit abstention result emitted when routing cannot establish safe support."""

    code: str
    reason: str


class RouteResult(BaseModel):
    """Discriminated route outcome."""

    candidate: Optional[Candidate] = None
    abstain: Optional[Abstain] = None


def classify_intent(
    query: str,
    requested_versions: Optional[Sequence[str]] = None,
) -> IntentType:
    """
    Classifies query intent into exact_fact, comparison, or explanation.
    Ambiguous, compound multi-clause, or open-ended questions default safely to 'explanation'
    so the structured fast path never drops secondary caveats or requested attributes.
    """
    q_low = query.lower().strip()
    versions = list(requested_versions or [])
    if len(versions) > 1 or re.search(
        r"\b(?:compare|comparison|difference|differ|changed|vs\.?|versus|between\s+(?:pg|postgres(?:ql)?|version)?\s*\d+)\b",
        q_low,
    ):
        return "comparison"

    has_param = bool(re.search(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", q_low))
    is_open_ended = bool(
        re.search(
            r"\b(?:why|explain|how\s+(?:does|much|many)|interact|impact|trade[- ]?off|tune|recommend|"
            r"allowed\s+values?|valid\s+values?|signif(?:y|ies)|disables?|overrid(?:e|den)|fall\s+back|"
            r"confirm\s+that|repeat\s+that)\b"
            r"|\band\s+(?:(?:on|in|for|under|with)\s+)?(?:what|where|when|how|which|why|can|does|is|are|do)\b"
            r"|\bwhen\b.*\bdefault\b",
            q_low,
        )
    )
    asks_fact_attr = bool(
        re.search(r"\b(?:default|defaults|minimum|min|maximum|max|restart|reload|what\s+is)\b", q_low)
    )
    if has_param and asks_fact_attr and not is_open_ended:
        return "exact_fact"
    return "explanation"


def _requested_attribute(query: str) -> Optional[str]:
    q_low = query.lower()
    if re.search(r"\bdefaults?\b", q_low):
        return "default"
    if re.search(r"\b(?:restart|reload|postmaster|sighup)\b", q_low):
        return "behavior"
    return None


def _validate_fact_provenance(
    facts: Sequence[TypedFactRecord],
    manifest: Optional[CorpusManifest],
) -> bool:
    """Ensures every structured fact passes span and manifest hash provenance checks."""
    if not facts:
        return False
    for f in facts:
        if f.review_status != "approved":
            return False
        if f.span_end <= f.span_start:
            return False
        if manifest is not None:
            entry = manifest.entries.get(f.source_chunk_id)
            if entry is None or entry.sha256 != f.source_hash:
                return False
    return True


def render_cited_facts(
    parameter_name: str,
    version: PgVersion,
    facts: Sequence[TypedFactRecord],
) -> str:
    """
    Deterministically renders all approved TypedFactRecord entries for a parameter/version,
    preserving conditional caveats and modalities rather than dropping secondary rows.
    """
    if not facts:
        raise ValueError("Cannot render empty fact list")

    clauses: List[str] = []
    for f in facts:
        if f.attribute_type == "default":
            if f.modality == "typical":
                base = f"In PostgreSQL {version}, {parameter_name} typically defaults to {f.raw_value}"
            elif f.modality == "sentinel":
                base = f"In PostgreSQL {version}, {parameter_name} defaults to {f.raw_value}"
            else:
                base = f"In PostgreSQL {version}, the default value of {parameter_name} is {f.raw_value}"
            if f.condition_text:
                base = f"{base} ({f.condition_text.strip().rstrip('.')})"
            clauses.append(f"{base} [^{f.source_chunk_id}].")
        elif f.attribute_type == "behavior":
            detail = f.condition_text.strip().rstrip(".") if f.condition_text else f.raw_value
            clauses.append(f"In PostgreSQL {version}, {parameter_name}: {detail} [^{f.source_chunk_id}].")
        else:
            clauses.append(f"In PostgreSQL {version}, {parameter_name} ({f.attribute_type}) is {f.raw_value} [^{f.source_chunk_id}].")

    return " ".join(clauses)


def route_structured_fast_path(
    query: str,
    parameter_name: Optional[str],
    target_versions: Sequence[PgVersion],
    corpus_revision: str,
    fact_repo: FactRepository,
    manifest: Optional[CorpusManifest] = None,
) -> Optional[RouteResult]:
    """
    Attempts to satisfy exact_fact or comparison requests from reviewed TypedFactRecord rows.
    Returns None when structured facts do not fully cover requested versions/attributes,
    allowing the caller to fall back cleanly to hybrid retrieval + synthesis.
    """
    if not parameter_name or not target_versions:
        return None

    intent = classify_intent(query, requested_versions=target_versions)
    attr = _requested_attribute(query)
    if intent == "explanation" or attr is None:
        return None

    if intent == "exact_fact" and len(target_versions) == 1:
        ver = target_versions[0]
        facts = fact_repo.get_approved_facts(corpus_revision, ver, parameter_name, attr)
        if not _validate_fact_provenance(facts, manifest):
            return None
        rendered = render_cited_facts(parameter_name, ver, facts)
        return RouteResult(
            candidate=Candidate(
                source="structured",
                answer=rendered,
                cited_facts=list(facts),
                citation_ids=[f.source_chunk_id for f in facts],
                intent="exact_fact",
            )
        )

    if intent == "comparison" and len(target_versions) >= 2:
        rendered_parts: List[str] = []
        all_facts: List[TypedFactRecord] = []
        for ver in target_versions:
            facts = fact_repo.get_approved_facts(corpus_revision, ver, parameter_name, attr)
            if not _validate_fact_provenance(facts, manifest):
                # Do not guess or carry over facts from another version; fall back to RAG/abstention
                return None
            rendered_parts.append(render_cited_facts(parameter_name, ver, facts))
            all_facts.extend(facts)
        return RouteResult(
            candidate=Candidate(
                source="compare",
                answer=" ".join(rendered_parts),
                cited_facts=all_facts,
                citation_ids=[f.source_chunk_id for f in all_facts],
                intent="comparison",
            )
        )

    return None
