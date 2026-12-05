"""
admission.py: Semantic cache admission gate and batched live-corpus freshness validation.
Prevents high-similarity collisions across different attributes, negation, modality,
signs, context revisions, or tenants.
"""

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from evidenceflow.cache.models import CachedCitation
from evidenceflow.cache.validator import CorpusDatabase, extract_citation_info
from evidenceflow.graph.router import classify_intent
from evidenceflow.verification.typed_facts import (
    NEGATION_RE,
    detect_attribute,
    detect_comparison_op,
    detect_modality,
)


def extract_semantic_signature(query: str) -> Dict[str, Any]:
    """Extracts typed semantic guard features from a query string."""
    lowered = query.lower()
    params = frozenset(re.findall(r"\b[a-z][a-z0-9_]*_[a-z0-9_]+\b", lowered))
    numbers = frozenset(re.findall(r"(?<![\w.+-])-?\d+(?:\.\d+)?[a-z]*(?![\w+-])", lowered))
    return {
        "params": params,
        "numbers": numbers,
        "attribute": detect_attribute(lowered),
        "negated": bool(NEGATION_RE.search(lowered)),
        "comparison_op": detect_comparison_op(lowered),
        "modality": detect_modality(lowered),
        "intent": classify_intent(query),
    }


def is_semantically_admissible_hit(
    incoming_query: str,
    cached_query: str,
    incoming_context_revision: Optional[int] = None,
    cached_context_revision: Optional[int] = None,
    incoming_principal: Optional[str] = None,
    cached_principal: Optional[str] = None,
) -> Tuple[bool, Optional[str]]:
    """
    Validates that incoming_query and cached_query share identical typed intent,
    entities, numbers/signs, attribute, negation polarity, modality, and tenant/context scope.
    """
    if incoming_principal != cached_principal:
        return False, "PRINCIPAL_MISMATCH"
    if (
        incoming_context_revision is not None
        and cached_context_revision is not None
        and incoming_context_revision != cached_context_revision
    ):
        return False, "CONTEXT_REVISION_MISMATCH"

    in_sig = extract_semantic_signature(incoming_query)
    c_sig = extract_semantic_signature(cached_query)

    if in_sig["params"] != c_sig["params"]:
        return False, "ENTITY_MISMATCH"
    if in_sig["numbers"] != c_sig["numbers"]:
        return False, "NUMERIC_OR_SIGN_MISMATCH"
    if in_sig["attribute"] != c_sig["attribute"]:
        return False, "ATTRIBUTE_MISMATCH"
    if in_sig["negated"] != c_sig["negated"]:
        return False, "POLARITY_MISMATCH"
    if in_sig["comparison_op"] != c_sig["comparison_op"]:
        return False, "COMPARISON_OP_MISMATCH"
    if in_sig["modality"] != c_sig["modality"]:
        return False, "MODALITY_MISMATCH"
    if in_sig["intent"] != c_sig["intent"]:
        return False, "INTENT_MISMATCH"

    return True, None


def batch_fetch_live_hashes(
    passage_ids: Sequence[str],
    db: CorpusDatabase,
) -> Dict[str, Optional[str]]:
    """Fetches current evidence hashes in batch if supported by db, else per ID."""
    batch_fn = getattr(db, "get_chunk_hashes_batch", None)
    if callable(batch_fn):
        return dict(batch_fn(list(passage_ids)))
    return {pid: db.get_chunk_hash(pid) for pid in passage_ids}


def validate_citations_batched(
    cached_citations: Sequence[Any],
    db: CorpusDatabase,
) -> Tuple[bool, Optional[str], List[str]]:
    """Validates cached citations against live corpus hashes in a single batched lookup."""
    if not cached_citations:
        return False, "NO_CITATIONS", []

    parsed: List[Tuple[str, str]] = []
    for item in cached_citations:
        pid, cached_hash = extract_citation_info(item)
        if not isinstance(pid, str) or not pid.strip():
            return False, "INVALID_CITATION", []
        if not isinstance(cached_hash, str) or not cached_hash.strip():
            return False, f"INVALID_CACHED_HASH:{pid}", []
        parsed.append((pid, cached_hash))

    live_hashes = batch_fetch_live_hashes([pid for pid, _ in parsed], db)
    for pid, cached_hash in parsed:
        live_hash = live_hashes.get(pid)
        if live_hash is None:
            return False, f"PASSAGE_NOT_FOUND:{pid}", [pid]
        if not isinstance(live_hash, str) or not live_hash.strip():
            return False, f"INVALID_LIVE_HASH:{pid}", [pid]
        if live_hash != cached_hash:
            return False, f"HASH_MISMATCH:{pid}", [pid]

    return True, None, []
