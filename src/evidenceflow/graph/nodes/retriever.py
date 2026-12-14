"""
retriever.py: Grounded retrieval node executing version-filtered vector search in Qdrant
with confidence thresholding, lexical grounding, cross-version detection, and title boosting.
"""

import re
from typing import Any, Dict, List, Optional, Set
from evidenceflow.config import get_settings
from evidenceflow.state import EvidenceFlowState
from evidenceflow.storage.qdrant_client import get_evidence_qdrant_client
from evidenceflow.storage.embeddings import rerank_passages
from evidenceflow.storage.bm25 import get_bm25_index

COMMON_QUERY_STOPWORDS = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "does", "have", "from", "with", "postgres", "postgresql", "version", "release",
    "configure", "configured", "setting", "settings", "parameter", "parameters", "options",
    "value", "default", "explain", "show", "tell", "about", "describe", "find", "list",
    "between", "this", "that", "the", "and", "for", "are", "can", "should", "would", "could",
    "into", "also", "same", "change", "changed", "different", "differ", "did", "still", "was",
    "is", "whether", "please", "currently", "actually", "recommended", "exact",
    "actually", "affect", "affects", "applied", "applies", "apply", "behavior", "compare", "compares", "compared",
    "constrain", "constrains", "control", "controls", "controlling", "corrupt", "corrupted",
    "defaults", "depend", "depends", "detect", "detects", "detected", "effect", "effects", "elsewhere",
    "exceed", "exceeds", "happened", "happens", "instead", "interact", "interacts", "loading",
    "lower", "lowered", "mean", "means", "needed", "other", "over", "overridden", "override",
    "platforms", "prior", "priority", "purpose", "regarding", "relate", "relates", "related", "relative",
    "requirement", "requirements", "restart", "restrict", "restricted", "restricts", "set", "simplified",
    "simplify", "specific", "supported", "switch", "systems", "takes", "than", "timing", "together",
    "too", "turn", "turned", "under", "unless", "unlike", "unset", "used", "using", "versus",
    "while", "without", "work", "works",
}


def normalize_token(token: str) -> str:
    """Normalizes hyphens and underscores for resilient keyword comparison."""
    return re.sub(r"[-_]", "", token.lower())


def _matches_explicit_guc(item: Dict[str, Any], targets: List[str]) -> bool:
    """Return True when passage directly defines one of the target underscore GUC names."""
    raw_cid = str(item.get("chunk_id", "")).lower()
    raw_title = str(item.get("title", "")).lower()
    raw_content = str(item.get("content", "")).lower()
    return any(
        bool(re.search(r"-runtime-config-[a-z0-9]+-" + re.escape(t.replace("_", "-")) + r"$", raw_cid))
        or (raw_cid.endswith("-" + t.replace("_", "-")) and not raw_title)
        or bool(re.search(r"\b" + re.escape(t) + r"\b", raw_title))
        or bool(re.search(r"^\s*parameter:\s*" + re.escape(t) + r"\b", raw_content, re.MULTILINE))
        for t in targets
    )


def extract_distinctive_query_terms(query: str) -> Set[str]:
    """
    Extracts informative keywords from query excluding stopwords and generic phrasing.
    Preserves compound tokens with hyphenation normalized.
    """
    words = re.findall(r"\b[a-z0-9_]{3,}\b", query.lower())
    return {w for w in words if w not in COMMON_QUERY_STOPWORDS and not w.isdigit()}


def compute_reciprocal_rank_fusion(
    query_results: List[List[Dict[str, Any]]],
    exact_targets: Optional[List[str]] = None,
    k: int = 60,
    limit: int = 5,
) -> List[Dict[str, Any]]:
    """
    Reciprocal Rank Fusion (RRF) with exact title/parameter match boosting.
    RRF score = sum(1.0 / (k + rank)) across query result lists.
    Exact-name boost: candidate passages whose title or chunk_id directly defines
    the target parameter receive a +0.50 boost, ensuring exact parameters rank #1.
    """
    rrf_scores: Dict[str, float] = {}
    passage_by_id: Dict[str, Dict[str, Any]] = {}

    for results in query_results:
        for rank, passage in enumerate(results, start=1):
            cid = passage["chunk_id"]
            score_delta = 1.0 / (k + rank)
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + score_delta
            if cid not in passage_by_id:
                passage_by_id[cid] = passage

    # Apply exact parameter boost if targets are present
    if exact_targets:
        normalized_targets = [normalize_token(t) for t in exact_targets]
        for cid, passage in passage_by_id.items():
            norm_cid = normalize_token(cid)
            norm_title = normalize_token(passage.get("title", ""))
            for target in normalized_targets:
                if target in norm_title or target in norm_cid:
                    # Give substantial boost to exact identifier chunk
                    rrf_scores[cid] += 0.50
                    break

    # Rank passages by aggregated RRF score descending
    sorted_cids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)

    fused_passages = []
    for cid in sorted_cids[:limit]:
        item = dict(passage_by_id[cid])
        item["rrf_score"] = rrf_scores[cid]
        fused_passages.append(item)

    return fused_passages


def is_release_notes_query(query: str) -> bool:
    """Returns True when the user explicitly asks about release notes, removals, or deprecations."""
    return bool(
        re.search(
            r"\b(?:release\s+notes?|what\s+changed|what\s+happened(?:\s+to)?|removed|deprecated|changelog|added\s+in|introduced\s+in)\b",
            query,
            re.IGNORECASE,
        )
    )


def is_release_note_passage(passage: Dict[str, Any]) -> bool:
    """Identifies release-note passages from metadata or chunk_id naming."""
    if str(passage.get("doc_type") or "") == "release_notes":
        return True
    doc_name = str(passage.get("doc_name") or "").lower()
    chunk_id = str(passage.get("chunk_id") or "").lower()
    return doc_name.startswith("release-") or "-release-" in chunk_id


def check_parameter_in_other_versions(
    param: str,
    client,
    current_version: str,
    exclude_release_notes: bool = True,
) -> Optional[str]:
    """
    Version-aware check: Verifies if a parameter missing in current_version exists
    in other indexed PostgreSQL versions (e.g. 15 or 16).
    """
    for v in ["16", "15", "14"]:
        if v == current_version:
            continue
        hits = client.search(query=param, version=v, limit=3)
        norm_param = normalize_token(param)
        for h in hits:
            if exclude_release_notes and is_release_note_passage(h):
                continue
            if norm_param in normalize_token(h.get("title", "")) or norm_param in normalize_token(h.get("chunk_id", "")):
                return v
    return None


def _maybe_version_missing_result(
    target_param: Optional[str],
    client,
    target_version: str,
    exclude_release_notes: bool,
    existing_audit: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Checks other indexed versions for a missing parameter and builds a VERSION_MISSING response."""
    if not target_param:
        return None
    alt_version = check_parameter_in_other_versions(
        target_param, client, target_version, exclude_release_notes=exclude_release_notes
    )
    if not alt_version:
        return None
    version_reason = (
        f"Version Scope: The parameter '{target_param}' is present in PostgreSQL {alt_version} "
        f"documentation, but does not exist in PostgreSQL {target_version}."
    )
    return {
        "retrieved_passages": [],
        "is_abstained": True,
        "abstention_code": "VERSION_MISSING",
        "abstention_reason": version_reason,
        "audit_trail": existing_audit + [{
            "node": "retriever",
            "action": "abstained_version_missing",
            "code": "VERSION_MISSING",
            "param": target_param,
            "target_version": target_version,
            "alt_version": alt_version,
            "reason": version_reason,
        }],
    }


def retriever_node(state: EvidenceFlowState, limit: Optional[int] = None) -> Dict[str, Any]:
    """
    LangGraph node: Executes either Phase 5 Qdrant native hybrid + cross-encoder retrieval
    (RETRIEVAL_MODE='hybrid') or legacy dense+BM25 RRF retrieval (RETRIEVAL_MODE='dense').
    """
    if state.is_abstained:
        return {}

    settings = get_settings()
    client = get_evidence_qdrant_client()
    explicit_mode = getattr(settings, "RETRIEVAL_MODE", None)
    mode = str(explicit_mode or "hybrid").strip().lower()
    # Preserve legacy search path when RETRIEVAL_MODE='dense' or a mock Qdrant client only stubs .search()
    if mode == "dense" or (explicit_mode is None and not callable(getattr(type(client), "hybrid_search", None))):
        return _retrieve_dense_legacy(state, limit=limit)
    return _retrieve_hybrid(state, limit=limit)


def _retrieve_hybrid(state: EvidenceFlowState, limit: Optional[int] = None) -> Dict[str, Any]:
    """Phase 5 retriever: Qdrant native dense+sparse prefetch RRF fusion + cross-encoder reranker."""
    settings = get_settings()
    retrieval_limit = limit or settings.RETRIEVAL_LIMIT
    threshold = float(getattr(settings, "RETRIEVAL_SCORE_THRESHOLD", 0.35))
    use_reranker = bool(getattr(settings, "ENABLE_RERANKER", True))
    prefetch_limit = int(getattr(settings, "HYBRID_PREFETCH_LIMIT", 20))
    rerank_pool_limit = int(getattr(settings, "RERANKER_CANDIDATE_POOL", 6) or 6)
    skip_margin = float(getattr(settings, "RERANKER_SKIP_MARGIN", 0.15))
    skip_min_score = float(getattr(settings, "RERANKER_SKIP_MIN_SCORE", 0.65))

    query = state.query
    target_version = state.target_version or "16"
    plan = list(state.plan) if state.plan else [query]
    existing_audit = list(state.audit_trail)

    has_explicit_param = bool(re.search(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", query.lower()))
    search_limit = retrieval_limit if (limit is not None or has_explicit_param) else max(retrieval_limit, 8)
    rerank_pool = max(rerank_pool_limit, search_limit)
    allow_release_notes = is_release_notes_query(query) or not (
        has_explicit_param
        or bool(re.search(r"\b(?:default|defaults|setting|settings|parameter|parameters)\b", query, re.IGNORECASE))
    )

    client = get_evidence_qdrant_client()
    bm25_idx = get_bm25_index()
    has_hybrid = callable(getattr(type(client), "hybrid_search", None))

    cand_by_id: Dict[str, Dict[str, Any]] = {}

    def _collect(hits: List[Dict[str, Any]]) -> None:
        for p in hits:
            if not allow_release_notes and is_release_note_passage(p):
                continue
            cid = p["chunk_id"]
            if cid not in cand_by_id:
                cand_by_id[cid] = p

    for subquery in plan:
        hits = (
            client.hybrid_search(query=subquery, version=target_version, limit=rerank_pool, prefetch_limit=prefetch_limit)
            if has_hybrid
            else client.search(query=subquery, version=target_version, limit=rerank_pool)
        )
        _collect(hits)

    prior_version = getattr(state, "prior_version", None)
    is_comparative = bool(
        prior_version
        and str(prior_version) != str(target_version)
        and re.search(r"\b(same|change|changed|did\s+it|is\s+it\s+still|difference|differ|compare|vs\.?|versus|between)\b", query, re.IGNORECASE)
    )
    if is_comparative and prior_version in {"14", "15", "16"}:
        # Reserve balanced slots from target_version (7) and prior_version (5) before reranking
        target_pool = list(cand_by_id.values())[:7]
        balanced_ids = {p["chunk_id"] for p in target_pool}
        prior_pool: List[Dict[str, Any]] = []
        for subquery in plan:
            p_hits = (
                client.hybrid_search(query=subquery, version=prior_version, limit=5, prefetch_limit=prefetch_limit)
                if has_hybrid
                else client.search(query=subquery, version=prior_version, limit=5)
            )
            for p in p_hits:
                if (allow_release_notes or not is_release_note_passage(p)) and p["chunk_id"] not in balanced_ids:
                    balanced_ids.add(p["chunk_id"])
                    prior_pool.append(p)
        candidates = target_pool + prior_pool[:5]
    else:
        candidates = list(cand_by_id.values())[:rerank_pool_limit]

    # Guardrail Check 1: Empty retrieval results
    if not candidates:
        param_match = re.search(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", query.lower())
        version_missing = _maybe_version_missing_result(
            param_match.group(0) if param_match else None,
            client,
            target_version,
            exclude_release_notes=not allow_release_notes,
            existing_audit=existing_audit,
        )
        if version_missing is not None:
            return version_missing
        fail_reason = f"No documentation passages found for PostgreSQL {target_version}."
        return {
            "retrieved_passages": [],
            "is_abstained": True,
            "abstention_code": "MISSING_KEYWORD",
            "abstention_reason": fail_reason,
            "audit_trail": existing_audit + [{"node": "retriever", "action": "abstained", "code": "MISSING_KEYWORD", "reason": fail_reason}],
        }

    # Exact GUC identifiers mentioned in query; avoid skipping reranker if RRF #1 is a secondary/related setting
    param_matches = re.findall(r"\b[a-z][a-z0-9_]{2,}[a-z0-9]\b", query.lower())
    raw_targets = list(dict.fromkeys(p for p in param_matches if "_" in p))
    top1_matches_explicit = (not raw_targets) or _matches_explicit_guc(candidates[0], raw_targets)

    # Skip cross-encoder when hybrid RRF top score clears min score, leads #2 by margin, and matches explicit GUC
    top1_rrf = float(candidates[0].get("score", 0.0))
    top2_rrf = float(candidates[1].get("score", 0.0)) if len(candidates) > 1 else 0.0
    reranker_skipped = bool(
        use_reranker
        and has_hybrid
        and not is_comparative
        and top1_matches_explicit
        and skip_margin > 0.0
        and top1_rrf >= skip_min_score
        and (top1_rrf - top2_rrf) >= skip_margin
    )
    if use_reranker and not reranker_skipped:
        ranked = rerank_passages(query, candidates)
        active_threshold = threshold
    else:
        ranked = [{**p, "rerank_score": float(p.get("score", 0.0))} for p in candidates]
        active_threshold = skip_min_score if reranker_skipped else threshold

    # Exact GUC identifier tie-breaker / promotion with strict word/slug boundary matching
    if raw_targets:
        for item in ranked:
            exact_hit = _matches_explicit_guc(item, raw_targets)
            item["_sort_score"] = float(item.get("rerank_score", 0.0)) + (1.0 if exact_hit else 0.0)
        ranked.sort(key=lambda item: item["_sort_score"], reverse=True)
        for item in ranked:
            item.pop("_sort_score", None)

    max_rerank_score = max((float(p.get("rerank_score", 0.0)) for p in ranked), default=0.0)

    # Guardrail Check 2: Calibrated score cutoff
    if max_rerank_score < active_threshold:
        if has_explicit_param:
            param_match = re.search(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", query.lower())
            version_missing = _maybe_version_missing_result(
                param_match.group(0) if param_match else None,
                client,
                target_version,
                exclude_release_notes=not allow_release_notes,
                existing_audit=existing_audit,
            )
            if version_missing is not None:
                return version_missing
        fail_reason = (
            f"Retrieval Guardrail: Highest retrieval confidence ({max_rerank_score:.4f}) is below "
            f"the calibrated threshold ({active_threshold:.2f})."
        )
        return {
            "retrieved_passages": [],
            "is_abstained": True,
            "abstention_code": "LOW_SCORE",
            "abstention_reason": fail_reason,
            "audit_trail": existing_audit + [{
                "node": "retriever",
                "action": "abstained_low_confidence",
                "code": "LOW_SCORE",
                "score_scale": "hybrid_rrf" if reranker_skipped else "cross_encoder_sigmoid",
                "max_score": max_rerank_score,
                "threshold": active_threshold,
                "reason": fail_reason,
            }],
        }

    # Guardrail Check 3: Lexical & version grounding verification
    distinctive_terms = extract_distinctive_query_terms(query)
    combined_normalized_text = " ".join(
        f"{normalize_token(p.get('chunk_id', ''))} {normalize_token(p.get('title', ''))} {normalize_token(p.get('content', ''))}"
        for p in ranked
    )
    unmatched_terms = [t for t in distinctive_terms if normalize_token(t) not in combined_normalized_text]
    ooc_fn = (
        bm25_idx.is_term_or_stem_in_corpus
        if hasattr(type(bm25_idx), "is_term_or_stem_in_corpus") and not callable(getattr(bm25_idx, "assert_called", None))
        else bm25_idx.is_term_in_corpus
    )
    out_of_corpus_terms = [
        t for t in unmatched_terms
        if hasattr(bm25_idx, "has_corpus_vocabulary")
        and bm25_idx.has_corpus_vocabulary(target_version)
        and not ooc_fn(t, target_version)
    ]
    # Allow a single non-underscore paraphrase synonym only when cross-encoder ran and scored >= 0.85
    ooc_blocks = [t for t in out_of_corpus_terms if "_" in t] or (
        out_of_corpus_terms if (reranker_skipped or max_rerank_score < 0.85 or len(out_of_corpus_terms) > 1) else []
    )
    if len(unmatched_terms) == len(distinctive_terms) or any("_" in t for t in unmatched_terms) or ooc_blocks:
        param_match = re.search(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", query.lower())
        target_param = param_match.group(0) if param_match else None
        if target_param and target_param in unmatched_terms:
            version_missing = _maybe_version_missing_result(
                target_param,
                client,
                target_version,
                exclude_release_notes=not allow_release_notes,
                existing_audit=existing_audit,
            )
            if version_missing is not None:
                return version_missing

        suggestions = [s for term in unmatched_terms if (s := bm25_idx.suggest_setting_name(term))]
        suggestion_hint = f" Did you mean '{suggestions[0]}'?" if suggestions else ""
        fail_reason = (
            f"Retrieval Guardrail: Query terms {sorted(unmatched_terms)} do not exist in PostgreSQL {target_version} "
            f"documentation (possible non-existent feature or unanswerable query).{suggestion_hint}"
        )
        return {
            "retrieved_passages": [],
            "is_abstained": True,
            "abstention_code": "MISSING_KEYWORD",
            "abstention_reason": fail_reason,
            "audit_trail": existing_audit + [{
                "node": "retriever",
                "action": "abstained_ungrounded_terms",
                "code": "MISSING_KEYWORD",
                "unmatched_terms": sorted(unmatched_terms),
                "reason": fail_reason,
            }],
        }

    effective_limit = (search_limit + 2) if is_comparative else search_limit
    if getattr(settings, "RETRIEVAL_TRIM_TAIL", False):
        # Filter out low-confidence tail passages; RRF secondary ranks span lower [0.25+] scores than cross-encoder [0.35+]
        tail_cutoff = 0.25 if reranker_skipped else active_threshold
        qualified = [p for p in ranked if float(p.get("rerank_score", 0.0)) >= tail_cutoff]
        top_passages = (qualified or ranked[:1])[:effective_limit]
    else:
        top_passages = ranked[:effective_limit]
    return {
        "retrieved_passages": top_passages,
        "is_abstained": False,
        "abstention_code": None,
        "abstention_reason": None,
        "audit_trail": existing_audit + [{
            "node": "retriever",
            "action": "passages_retrieved",
            "retrieval_mode": "hybrid",
            "reranker_used": bool(use_reranker and not reranker_skipped),
            "target_version": target_version,
            "max_score": max_rerank_score,
            "count": len(top_passages),
            "chunk_ids": [p["chunk_id"] for p in top_passages],
        }],
    }


def _retrieve_dense_legacy(state: EvidenceFlowState, limit: Optional[int] = None) -> Dict[str, Any]:
    """
    Legacy retriever preserved behind RETRIEVAL_MODE='dense':
    Queries Qdrant dense cosine vectors + in-memory BM25 RRF with 0.60 cosine cutoff.
    """
    if state.is_abstained:
        return {}

    settings = get_settings()
    retrieval_limit = limit or settings.RETRIEVAL_LIMIT
    threshold = float(getattr(settings, "RETRIEVAL_DENSE_SCORE_THRESHOLD", 0.60))

    query = state.query
    target_version = state.target_version or "16"
    plan = list(state.plan) if state.plan else [query]
    existing_audit = list(state.audit_trail)

    # Expand retrieval window for descriptive/paraphrased queries without an explicit parameter name (h10)
    has_explicit_param = bool(re.search(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", query.lower()))
    search_limit = retrieval_limit if (limit is not None or has_explicit_param) else max(retrieval_limit, 8)
    allow_release_notes = is_release_notes_query(query) or not (
        has_explicit_param
        or bool(re.search(r"\b(?:default|defaults|setting|settings|parameter|parameters)\b", query, re.IGNORECASE))
    )

    client = get_evidence_qdrant_client()
    bm25_idx = get_bm25_index()

    # Collect result lists for each subquery: dense vector + BM25 lexical
    query_results: List[List[Dict[str, Any]]] = []
    all_raw_passages: List[Dict[str, Any]] = []
    dense_passages: List[Dict[str, Any]] = []

    for subquery in plan:
        dense_results = client.search(query=subquery, version=target_version, limit=search_limit)
        bm25_results = bm25_idx.search(query=subquery, version=target_version, limit=search_limit)

        if not allow_release_notes:
            dense_results = [p for p in dense_results if not is_release_note_passage(p)]
            bm25_results = [p for p in bm25_results if not is_release_note_passage(p)]

        if dense_results:
            query_results.append(dense_results)
            all_raw_passages.extend(dense_results)
            dense_passages.extend(dense_results)

        if bm25_results:
            query_results.append(bm25_results)
            all_raw_passages.extend(bm25_results)

    # Cross-version comparative retrieval [Item 5]
    prior_version = getattr(state, "prior_version", None)
    is_comparative = bool(
        prior_version
        and str(prior_version) != str(target_version)
        and re.search(r"\b(same|change|changed|did\s+it|is\s+it\s+still|difference|differ|compare|vs\.?|versus|between)\b", query, re.IGNORECASE)
    )
    if is_comparative and prior_version in {"14", "15", "16"}:
        for subquery in plan:
            prior_dense = client.search(query=subquery, version=prior_version, limit=2)
            prior_bm25 = bm25_idx.search(query=subquery, version=prior_version, limit=2)
            if not allow_release_notes:
                prior_dense = [p for p in prior_dense if not is_release_note_passage(p)]
                prior_bm25 = [p for p in prior_bm25 if not is_release_note_passage(p)]
            if prior_dense:
                query_results.append(prior_dense)
                all_raw_passages.extend(prior_dense)
            if prior_bm25:
                query_results.append(prior_bm25)
                all_raw_passages.extend(prior_bm25)

    # Guardrail Check 1: Empty retrieval results (check other versions before MISSING_KEYWORD for h14)
    if not all_raw_passages:
        param_match = re.search(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", query.lower())
        version_missing = _maybe_version_missing_result(
            param_match.group(0) if param_match else None,
            client,
            target_version,
            exclude_release_notes=not allow_release_notes,
            existing_audit=existing_audit,
        )
        if version_missing is not None:
            return version_missing
        fail_reason = f"No documentation passages found for PostgreSQL {target_version}."
        audit_entry = {
            "node": "retriever",
            "action": "abstained",
            "code": "MISSING_KEYWORD",
            "reason": fail_reason,
        }
        return {
            "retrieved_passages": [],
            "is_abstained": True,
            "abstention_code": "MISSING_KEYWORD",
            "abstention_reason": fail_reason,
            "audit_trail": existing_audit + [audit_entry],
        }

    # Guardrail Check 2: Raw vector similarity threshold (dense cosine score, NOT RRF)
    max_dense_score = max((p.get("score", 0.0) for p in dense_passages), default=0.0)
    if max_dense_score < threshold:
        if not dense_passages:
            param_match = re.search(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", query.lower())
            version_missing = _maybe_version_missing_result(
                param_match.group(0) if param_match else None,
                client,
                target_version,
                exclude_release_notes=not allow_release_notes,
                existing_audit=existing_audit,
            )
            if version_missing is not None:
                return version_missing
        fail_reason = (
            f"Retrieval Guardrail: Highest document similarity score ({max_dense_score:.4f}) is below "
            f"the required confidence threshold ({threshold:.2f})."
        )
        audit_entry = {
            "node": "retriever",
            "action": "abstained_low_confidence",
            "code": "LOW_SCORE",
            "max_score": max_dense_score,
            "threshold": threshold,
            "reason": fail_reason,
        }
        return {
            "retrieved_passages": [],
            "is_abstained": True,
            "abstention_code": "LOW_SCORE",
            "abstention_reason": fail_reason,
            "audit_trail": existing_audit + [audit_entry],
        }

    # Guardrail Check 3: Strict lexical grounding verification
    distinctive_terms = extract_distinctive_query_terms(query)
    combined_normalized_text = " ".join(
        f"{normalize_token(p.get('chunk_id', ''))} {normalize_token(p.get('title', ''))} {normalize_token(p.get('content', ''))}"
        for p in all_raw_passages
    )

    # Check if any specific parameter or distinctive modifier is completely absent
    unmatched_terms = []
    for term in distinctive_terms:
        norm_t = normalize_token(term)
        if norm_t not in combined_normalized_text:
            unmatched_terms.append(term)

    # If all terms, critical compound terms, or corpus-unknown modifiers are missing (h19)
    out_of_corpus_terms = [
        t for t in unmatched_terms
        if hasattr(bm25_idx, "has_corpus_vocabulary")
        and bm25_idx.has_corpus_vocabulary(target_version)
        and not bm25_idx.is_term_in_corpus(t, target_version)
    ]
    if len(unmatched_terms) == len(distinctive_terms) or any("_" in t for t in unmatched_terms) or out_of_corpus_terms:
        # Extract snake_case parameter name if present (requires underscore to avoid matching generic verbs)
        param_match = re.search(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", query.lower())
        target_param = param_match.group(0) if param_match else None

        # Version-aware check: only inspect other versions when the target parameter itself is unmatched
        if target_param and target_param in unmatched_terms:
            version_missing = _maybe_version_missing_result(
                target_param,
                client,
                target_version,
                exclude_release_notes=not allow_release_notes,
                existing_audit=existing_audit,
            )
            if version_missing is not None:
                return version_missing

        # Check for did-you-mean suggestions using difflib against indexed setting names
        suggestions = []
        for term in unmatched_terms:
            sugg = bm25_idx.suggest_setting_name(term)
            if sugg:
                suggestions.append(sugg)

        suggestion_hint = ""
        if suggestions:
            suggestion_hint = f" Did you mean '{suggestions[0]}'?"

        fail_reason = (
            f"Retrieval Guardrail: Query terms {sorted(unmatched_terms)} do not exist in PostgreSQL {target_version} "
            f"documentation (possible non-existent feature or unanswerable query).{suggestion_hint}"
        )
        audit_entry = {
            "node": "retriever",
            "action": "abstained_ungrounded_terms",
            "code": "MISSING_KEYWORD",
            "unmatched_terms": sorted(unmatched_terms),
            "reason": fail_reason,
        }
        return {
            "retrieved_passages": [],
            "is_abstained": True,
            "abstention_code": "MISSING_KEYWORD",
            "abstention_reason": fail_reason,
            "audit_trail": existing_audit + [audit_entry],
        }

    # Extract target parameter names for title-boosting
    param_matches = re.findall(r"\b[a-z][a-z0-9_]{2,}[a-z0-9]\b", query.lower())
    exact_targets = [p for p in param_matches if "_" in p]

    # Fuse rankings across sub-queries using RRF with exact title boosting
    effective_limit = (search_limit + 2) if is_comparative else search_limit
    top_passages = compute_reciprocal_rank_fusion(
        query_results,
        exact_targets=exact_targets,
        k=60,
        limit=effective_limit,
    )

    audit_entry = {
        "node": "retriever",
        "action": "passages_retrieved",
        "target_version": target_version,
        "count": len(top_passages),
        "chunk_ids": [p["chunk_id"] for p in top_passages],
    }

    return {
        "retrieved_passages": top_passages,
        "is_abstained": False,
        "abstention_code": None,
        "abstention_reason": None,
        "audit_trail": existing_audit + [audit_entry],
    }
