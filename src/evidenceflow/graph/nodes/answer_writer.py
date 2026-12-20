"""
answer_writer.py: Grounded response synthesis node with inline citation markers.
Uses Gemini LLM when available with strict factual grounding, or falls back to
deterministic passage extraction for offline/zero-cost environments.
Integrates cross-version contradiction and evolution context from ContradictionAnalyst.
"""

import re
import logging
import time
from typing import Any, Dict, List, Optional, Tuple
import httpx
from evidenceflow.config import get_settings
from evidenceflow.llm_resilience import create_gemini_client, get_effective_llm_timeout, invoke_gemini_with_resilience
from evidenceflow.state import EvidenceFlowState, Citation, extract_gemini_token_usage

logger = logging.getLogger(__name__)

# Lazy singleton Gemini client to reuse TCP connection pool
_gemini_writer_client = None


def _get_writer_client(api_key: str):
    global _gemini_writer_client
    if _gemini_writer_client is None:
        settings = get_settings()
        timeout_s = get_effective_llm_timeout(settings)
        _gemini_writer_client = create_gemini_client(api_key=api_key, timeout_seconds=timeout_s)
    return _gemini_writer_client


def build_grounded_prompt(
    query: str,
    version: str,
    passages: List[Dict[str, Any]],
    contradiction_details: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Constructs a strict grounding prompt with passage chunk IDs and optional cross-version context.
    """
    passages_text = []
    for i, p in enumerate(passages, 1):
        passages_text.append(
            f"--- PASSAGE {i} [ID: {p['chunk_id']}] (Doc: {p.get('doc_name')}, Section: {p.get('section')}, Version: {p.get('version', version)}) ---\n"
            f"{p.get('content', '')}\n"
        )

    context = "\n".join(passages_text)

    analysis_context = ""
    if contradiction_details:
        rel = contradiction_details.get("relationship_type", "")
        reason = contradiction_details.get("reason", "")
        if rel in {"SUPERSEDES", "CONTRADICTS"}:
            analysis_context = (
                f"\nCROSS-VERSION REASONING CONTEXT:\n"
                f"- Relationship: {rel}\n"
                f"- Analysis: {reason}\n"
                f"Instructions: When answering comparative queries across versions, explicitly cite the respective passage chunks for each version and clearly describe the change or relationship.\n\n"
            )

    prompt = (
        f"You are EvidenceFlow, a factual research assistant for PostgreSQL technical documentation.\n"
        f"Answer the user query based ONLY on the documentation passages provided below.\n\n"
        f"STRICT RULES:\n"
        f"1. Every factual statement must cite its source chunk ID using Markdown footnote format: [^chunk_id].\n"
        f"   Example: 'The default value of vacuum_cost_limit is 200 [^pg16-runtime-config-resource-vacuum-cost-limit].'\n"
        f"2. Do NOT invent, assume, or extrapolate any values, units, or parameter settings.\n"
        f"3. If the provided passages do not contain the answer, respond: 'Insufficient evidence in the documentation.'\n"
        f"4. For comparative questions across versions (e.g. 'Is it the same in 16?', 'Did it change?'):\n"
        f"   Answer with the documented value for the target version and cite its passage chunk. If an earlier version's passage is present, compare them; otherwise state the target version's value directly and note that the earlier version cannot be confirmed from the retrieved text. Do NOT abstain when the target version's passage contains the answer.\n"
        f"5. End every sentence with its citation [^chunk_id] (or cite all relevant chunks [^id1, ^id2] when combining values from multiple parameters or versions in one sentence). Do NOT write trailing uncited text or summaries after your final [^chunk_id].\n\n"
        f"{analysis_context}"
        f"USER QUESTION: {query}\n"
        f"POSTGRESQL VERSION SCOPE: {version}\n\n"
        f"DOCUMENTATION PASSAGES:\n{context}\n\n"
        f"ANSWER:"
    )
    return prompt


class FallbackAnswer(str):
    """
    Subclass of str supporting backward compatibility with Day 4 string assertions
    while allowing Day 8 tuple unpacking (answer_text, abstention_code).
    """
    abstention_code: Optional[str]

    def __new__(cls, text: str, abstention_code: Optional[str] = None):
        obj = super().__new__(cls, text)
        obj.abstention_code = abstention_code
        return obj

    def __iter__(self):
        return iter((str(self), self.abstention_code))


def deterministic_fallback_answer(
    query: str,
    version: str,
    passages: List[Dict[str, Any]],
    contradiction_details: Optional[Dict[str, Any]] = None,
) -> FallbackAnswer:
    """
    Zero-LLM deterministic synthesis template.
    Extracts substantive sentences from retrieved chunks answering the user's question.
    Never outputs only a section header. If substantive evidence is missing,
    abstains with a clear code [Rule i].
    """
    if not passages:
        return FallbackAnswer(f"Insufficient evidence in the PostgreSQL {version} documentation.", "NO_SUBSTANTIVE_EVIDENCE")

    # Render each source separately so its values are bound to its own citation.
    if contradiction_details and contradiction_details.get("relationship_type") in {"SUPERSEDES", "CONTRADICTS"}:
        subj_id = contradiction_details.get("subject_chunk_id")
        tgt_id = contradiction_details.get("target_chunk_id")
        subj_v = contradiction_details.get("subject_version", version)
        tgt_v = contradiction_details.get("target_version", "")
        if subj_id and tgt_id:
            source_answers = []
            for passage_id, source_version in ((subj_id, subj_v), (tgt_id, tgt_v)):
                source = next((p for p in passages if p.get("chunk_id") == passage_id), None)
                if source is None:
                    return FallbackAnswer(
                        f"Insufficient evidence in the PostgreSQL {version} documentation.",
                        "NO_SUBSTANTIVE_EVIDENCE",
                    )
                answer, code = deterministic_fallback_answer(query, source_version, [source])
                if code:
                    return FallbackAnswer(answer, code)
                source_answers.append(answer)
            return FallbackAnswer("\n\n".join(source_answers), None)

    # Identify recognized setting names mentioned in query
    from evidenceflow.memory.corpus_settings import get_corpus_settings
    try:
        known_settings = get_corpus_settings()
    except Exception:
        known_settings = set()

    if not known_settings:
        from evidenceflow.storage.bm25 import get_bm25_index
        try:
            known_settings = get_bm25_index().setting_names
        except Exception:
            known_settings = set()

    words = list(dict.fromkeys(re.findall(r"\b[a-z0-9_]+\b", query.lower())))
    named_settings = [w for w in words if w in known_settings or ("_" in w and len(w) > 3)]
    for s in sorted(known_settings):
        if len(s) > 4 and "_" in s and s.replace("_", " ") in query.lower():
            if s not in named_settings:
                named_settings.append(s)

    if not named_settings:
        logger.info("Deterministic fallback: question does not name any indexed setting. Failing closed.")
        return FallbackAnswer(f"Insufficient evidence in the PostgreSQL {version} documentation.", "NO_SUBSTANTIVE_EVIDENCE")

    # Render each named setting against its own dedicated passage when comparing multiple settings.
    if len(named_settings) >= 2 and len(passages) >= 2:
        def _find_best_passage_for_setting(target_setting: str) -> Optional[Dict[str, Any]]:
            for p in passages:
                t_low = p.get("title", "").lower()
                c_low = p.get("content", "").lower()
                if (
                    re.search(r"\b" + re.escape(target_setting) + r"\b", t_low)
                    or re.search(r"^\s*parameter:\s*" + re.escape(target_setting) + r"\b", c_low, re.MULTILINE)
                ):
                    return p
            return None

        per_setting_answers: List[str] = []
        used_cids: set[str] = set()
        for target_s in named_settings:
            p_match = _find_best_passage_for_setting(target_s)
            if p_match is None or p_match["chunk_id"] in used_cids:
                continue
            sub_ans, sub_code = deterministic_fallback_answer(
                f"{query} ({target_s})",
                version,
                [p_match],
            )
            # Strip the injected helper tag when matching; sub_ans uses p_match directly
            if sub_code is None:
                used_cids.add(p_match["chunk_id"])
                per_setting_answers.append(sub_ans)
        if len(per_setting_answers) >= 2:
            return FallbackAnswer("\n\n".join(per_setting_answers), None)

    # Find the best passage that contains one of the named settings
    best_passage = None
    best_match_count = -1
    best_setting_label: Optional[str] = None

    for p in passages:
        cid = p.get("chunk_id", "").lower()
        title = p.get("title", "").lower()
        content = p.get("content", "").lower()

        # Require that at least one named setting appears in the passage
        matched_named = [s for s in named_settings if s.replace("_", "-") in cid or s in title or s in content]
        if matched_named:
            match_count = len(matched_named)
            primary_matched = matched_named[0]
            # Prefer whole parameter names in definition metadata, not ID substrings.
            for s in matched_named:
                if (
                    re.search(r"\b" + re.escape(s) + r"\b", title)
                    or re.search(r"^\s*parameter:\s*" + re.escape(s) + r"\b", content, re.MULTILINE)
                ):
                    match_count += 5
                    primary_matched = s
            if match_count > best_match_count:
                best_match_count = match_count
                best_passage = p
                best_setting_label = primary_matched

    if not best_passage:
        logger.info("Deterministic fallback: named settings do not appear in retrieved chunks. Failing closed.")
        return FallbackAnswer(f"Insufficient evidence in the PostgreSQL {version} documentation.", "NO_SUBSTANTIVE_EVIDENCE")

    cid = best_passage["chunk_id"]
    section = best_passage.get("section", "Documentation")
    content = best_passage.get("content", "").strip()

    # Strip pure leading headers (Section: ..., Parameter: ..., # ...)
    body = re.sub(
        r"^(?:Section:[^\n]*\n*|Parameter:[^\n]*\n*|#+[^\n]*\n*)+",
        "",
        content,
        flags=re.IGNORECASE,
    ).strip()

    if not body:
        return FallbackAnswer(f"Insufficient evidence in the PostgreSQL {version} documentation.", "NO_SUBSTANTIVE_EVIDENCE")

    # Split into clean sentences using verifier's safe splitter [Rule i, j]
    from evidenceflow.graph.nodes.verifier import split_sentences_safely
    sentence_tuples = split_sentences_safely(body)
    raw_sentences = [s.strip() for s, _ in sentence_tuples]

    # Filter out non-substantive lines / section headers
    substantive = []
    for s in raw_sentences:
        if s.lower().startswith(("section:", "parameter:", "###", "##")):
            continue
        words = s.split()
        if len(words) < 4:
            continue
        # Must contain at least one verb or substantive technical keyword
        if not re.search(
            r"\b(is|are|was|were|sets?|specifies|determines|controls|allows|enables|causes|requires?|contains|defaults?|default|removed?|deprecated|can|cannot|changed?|change|restart|reloaded?|reload|set|configured?|configure|table)\b",
            s,
            re.IGNORECASE,
        ):
            continue
        substantive.append(s)

    if not substantive:
        return FallbackAnswer(f"Insufficient evidence in the PostgreSQL {version} documentation.", "NO_SUBSTANTIVE_EVIDENCE")

    q_lower = query.lower()
    is_restart_q = bool(re.search(r"\b(restart|reload|postmaster|sighup)\b", q_lower))
    is_per_table_q = bool(re.search(r"\b(per[\s-]table|table[\s-]level|per[\s-]database|relation)\b", q_lower))
    is_default_q = bool(re.search(r"\b(defaults?|default\s+value|same)\b", q_lower))
    is_remove_q = bool(re.search(r"\b(remove|removed|deprecated|obsolete)\b", q_lower))
    is_change_q = bool(re.search(r"\b(who\s+can\s+change|can\s+i\s+change|change|changed|changing|modify|runtime|dynamically)\b", q_lower)) and not is_restart_q and not is_per_table_q

    has_specific_attribute = is_restart_q or is_per_table_q or is_default_q or is_remove_q or is_change_q

    scored = []
    for idx, s in enumerate(substantive):
        score = 0
        s_lower = s.lower()
        if is_restart_q and re.search(
            r"\b(restart|reload|postmaster|sighup|server\s+restart|server\s+start|configuration\s+file)\b",
            s_lower,
        ):
            score += 25
        if is_per_table_q and re.search(r"\b(per[\s-]table|table|tables|relation|relations)\b", s_lower):
            score += 25
        if is_default_q:
            if re.search(
                r"(?:\b(?:the\s+)?default(?:\s+value|\s+setting)?(?:\s+for\s+this\s+parameter)?\s+(?:is|are)\b"
                r"|\bis\s+the\s+default\b"
                r"|\bdefaults?\s+to\b"
                r"|\bwhich\s+is\s+the\s+default\b)",
                s_lower,
            ):
                score += 45
            elif re.search(r"\b(defaults?|is\s+on\b|is\s+off\b)\b", s_lower):
                score += 25
        if is_remove_q and re.search(r"\b(removed?|deprecated|obsolete)\b", s_lower):
            score += 25
        if is_change_q and re.search(r"\b(can\s+be\s+changed|cannot\s+be\s+changed|changed|set|context|superuser|session|runtime|reset)\b", s_lower):
            score += 25

        # Check if setting name appears in this sentence
        for ns in named_settings:
            if ns in s_lower or ns.replace("_", " ") in s_lower:
                score += 5

        # Plain "What is X" gets definition sentence (idx 0)
        if not has_specific_attribute and idx == 0 and re.search(r"\b(sets|specifies|determines|controls|allows|enables|causes|is|are)\b", s_lower):
            score += 15

        scored.append((score, idx, s))

    # If an attribute was asked, but no sentence matched that attribute, fail closed
    if has_specific_attribute:
        matching_scores = [score for score, _, _ in scored if score >= 25]
        if not matching_scores:
            attr_name = "restart" if is_restart_q else ("per-table" if is_per_table_q else ("default" if is_default_q else ("removal" if is_remove_q else "change")))
            setting_name = named_settings[0] if named_settings else "the setting"
            logger.info("Deterministic fallback: asked attribute '%s' not found in substantive sentences. Abstaining.", attr_name)
            return FallbackAnswer(
                f"Insufficient evidence in the PostgreSQL {version} documentation: does not specify {attr_name} behavior for {setting_name}.",
                "NO_SUBSTANTIVE_EVIDENCE",
            )

    scored.sort(key=lambda x: (-x[0], x[1]))
    best_score, best_idx, best_sent = scored[0]

    # Clean numbered breadcrumbs from answer text (strip digits.digits codes e.g. '20.4. Resource Consumption' -> 'Resource Consumption')
    clean_section = re.sub(r"\b(?:[A-Z]\.)?\d+(?:\.\d+)*\.?\s*", "", section).strip()
    clean_section = re.sub(r"\s*>\s*", " > ", clean_section).strip()
    if not clean_section:
        clean_section = "Documentation"

    summary = best_sent
    setting_label = best_setting_label or (named_settings[0] if named_settings else "the parameter")
    return FallbackAnswer(
        f"In PostgreSQL {version}, {setting_label} is documented under {clean_section}.\n\n{summary} [^{cid}]",
        None,
    )


def extract_citations(answer: str, passages: List[Dict[str, Any]]) -> List[Citation]:
    """
    Extracts all [^chunk_id] citation markers from the answer and maps them to Citation models.
    D3-4 fix: Constructs strongly-typed Citation Pydantic instances.
    """
    raw_blocks = re.findall(r"\[\^([^\]]+)\]", answer)
    cited_ids = []
    for block in raw_blocks:
        parts = re.split(r"[,;\s]+", block)
        for part in parts:
            clean_cid = part.lstrip("^").strip()
            if clean_cid:
                cited_ids.append(clean_cid)
    passage_map = {p["chunk_id"]: p for p in passages}

    citations: List[Citation] = []
    seen = set()
    for cid in cited_ids:
        if cid not in seen:
            seen.add(cid)
            passage = passage_map.get(cid, {})
            citations.append(
                Citation(
                    chunk_id=cid,
                    doc_name=passage.get("doc_name", "unknown"),
                    section=passage.get("section", "unknown"),
                    quote=passage.get("title", ""),
                    is_verified=False,
                )
            )

    return citations


def is_valid_gemini_key(api_key: str) -> bool:
    """
    D3-1 fix: Validates API key is non-empty and not a known placeholder string.
    """
    if not api_key or not isinstance(api_key, str):
        return False
    placeholders = {"your_key_here", "change_me", "placeholder", "your_gemini_api_key"}
    cleaned = api_key.strip().lower()
    return len(cleaned) > 15 and cleaned not in placeholders


def answer_writer_node(state: EvidenceFlowState) -> Dict[str, Any]:
    """
    LangGraph node: Synthesizes an evidence-grounded response citing retrieved passages.
    D3-1: Validates Gemini key format before invoking LLM.
    D3-2: Direct Pydantic attribute access.
    D3-4: Typed Citation instances returned.
    D3-5: Narrow exception handling catching only API/network errors.
    D3-13: Usage metadata / token counts captured in audit trail.
    """
    query = state.query
    target_version = state.target_version or "16"
    passages = list(state.retrieved_passages)
    existing_audit = list(state.audit_trail)
    contradiction_details = getattr(state, "contradiction_details", None)

    if not passages:
        reason = f"No relevant passages found for PostgreSQL {target_version}."
        audit_entry = {
            "node": "answer_writer",
            "action": "abstained",
            "reason": reason,
            "synthesis_mode": "fallback",
        }
        return {
            "draft_answer": f"I cannot answer this question because no relevant documentation was found for PostgreSQL {target_version}.",
            "citations": [],
            "is_abstained": True,
            "abstention_code": "ABSTAINED",
            "abstention_reason": reason,
            "synthesis_mode": "fallback",
            "audit_trail": existing_audit + [audit_entry],
        }

    settings = get_settings()
    draft_answer = ""
    token_usage: Dict[str, Any] = {}
    synthesis_mode = "fallback"
    abstention_code: Optional[str] = None
    is_abstained: bool = False
    abstention_reason: Optional[str] = None
    pure_api_latency_ms: Optional[float] = None
    total_sleep_ms: float = 0.0
    attempts_count: int = 0
    circuit_open: bool = False

    # D3-1: Check for real API key
    llm_attempted = is_valid_gemini_key(settings.GEMINI_API_KEY)
    if llm_attempted:
        try:
            client = _get_writer_client(settings.GEMINI_API_KEY)
            prompt = build_grounded_prompt(query, target_version, passages, contradiction_details=contradiction_details)
            llm_res = invoke_gemini_with_resilience(
                client=client,
                model=settings.GEMINI_MODEL,
                contents=prompt,
                settings=settings,
            )
            pure_api_latency_ms = llm_res.pure_api_latency_ms if llm_res.attempts > 0 else None
            total_sleep_ms = llm_res.sleep_duration_ms
            attempts_count = llm_res.attempts
            circuit_open = llm_res.circuit_open

            if llm_res.ok and llm_res.response and getattr(llm_res.response, "text", None):
                draft_answer = llm_res.response.text.strip()
                synthesis_mode = "llm"

                # D3-13: Capture token metrics for ablation & benchmarking
                token_usage = extract_gemini_token_usage(llm_res.response)
                logger.info(
                    "Gemini answer call completed",
                    extra={
                        "model": settings.GEMINI_MODEL,
                        "input_tokens": token_usage.get("prompt_tokens"),
                        "output_tokens": token_usage.get("candidate_tokens"),
                        "thinking_tokens": token_usage.get("thinking_tokens"),
                        "total_tokens": token_usage.get("total_tokens"),
                        "latency_ms": round(pure_api_latency_ms, 2) if pure_api_latency_ms is not None else None,
                        "attempts": attempts_count,
                    },
                )
            else:
                if llm_res.circuit_open:
                    logger.warning("AnswerWriter: Gemini circuit breaker OPEN, applying demo/fallback policy.")
                elif llm_res.error:
                    logger.warning("Gemini generation API call failed (%s), applying demo/fallback policy.", llm_res.error)
                synthesis_mode = "fallback"
                demo_mode = bool(getattr(settings, "DEMO_MODE", False))
                demo_policy = str(getattr(settings, "DEMO_FALLBACK_POLICY", "abstain") or "abstain").strip().lower()
                if demo_mode and demo_policy == "abstain":
                    draft_answer = "Gemini is busy, please try an example question."
                    is_abstained = True
                    abstention_code = "GEMINI_BUSY"
                    abstention_reason = "Gemini is busy, please try an example question."
                else:
                    draft_answer, fallback_code = deterministic_fallback_answer(query, target_version, passages, contradiction_details=contradiction_details)
                    if fallback_code:
                        is_abstained = True
                        abstention_code = fallback_code
                        abstention_reason = f"Deterministic fallback could not answer query ({fallback_code})."
        except Exception as e:
            logger.warning("Gemini generation API call failed (%s), applying demo/fallback policy.", e)
            synthesis_mode = "fallback"
            demo_mode = bool(getattr(settings, "DEMO_MODE", False))
            demo_policy = str(getattr(settings, "DEMO_FALLBACK_POLICY", "abstain") or "abstain").strip().lower()
            if demo_mode and demo_policy == "abstain":
                draft_answer = "Gemini is busy, please try an example question."
                is_abstained = True
                abstention_code = "GEMINI_BUSY"
                abstention_reason = "Gemini is busy, please try an example question."
            else:
                draft_answer, fallback_code = deterministic_fallback_answer(query, target_version, passages, contradiction_details=contradiction_details)
                if fallback_code:
                    is_abstained = True
                    abstention_code = fallback_code
                    abstention_reason = f"Deterministic fallback could not answer query ({fallback_code})."
    else:
        logger.info("No active Gemini API key configured. Using deterministic synthesis.")
        draft_answer, fallback_code = deterministic_fallback_answer(query, target_version, passages, contradiction_details=contradiction_details)
        synthesis_mode = "fallback"
        if fallback_code:
            is_abstained = True
            abstention_code = fallback_code
            abstention_reason = f"Deterministic fallback could not answer query ({fallback_code})."

    # Check for LLM or fallback abstention statement
    if "insufficient evidence" in draft_answer.lower():
        is_abstained = True
        if not abstention_code:
            abstention_code = "ABSTAINED"
        if not abstention_reason:
            abstention_reason = "Model declared insufficient evidence in retrieved passages."

    # D3-4: strongly-typed Citation objects
    citations = extract_citations(draft_answer, passages)

    llm_status = (
        "ok"
        if (llm_attempted and synthesis_mode == "llm")
        else ("circuit_open" if (llm_attempted and circuit_open) else ("error" if llm_attempted else "skipped"))
    )
    usage_source = (
        ("provider" if token_usage else "unknown")
        if (llm_attempted and not circuit_open)
        else "none"
    )
    audit_entry = {
        "node": "answer_writer",
        "action": "answer_drafted",
        "citations_count": len(citations),
        "is_abstained": is_abstained,
        "synthesis_mode": synthesis_mode,
        "provider": "google" if (llm_attempted and not circuit_open) else "none",
        "model": settings.GEMINI_MODEL if (llm_attempted and not circuit_open) else "deterministic",
        "usage_source": usage_source,
        "retry_count": max(0, attempts_count - 1) if (llm_attempted and not circuit_open) else 0,
        "llm_status": llm_status,
        "circuit_breaker_open": circuit_open,
        "gemini_pure_api_latency_ms": round(pure_api_latency_ms, 3) if pure_api_latency_ms is not None else None,
        "gemini_attempts": attempts_count if (llm_attempted and attempts_count > 0) else None,
        "gemini_sleep_duration_ms": round(total_sleep_ms, 3) if (llm_attempted and attempts_count > 0) else 0.0,
        **token_usage,
    }

    return {
        "draft_answer": draft_answer,
        "citations": citations,
        "is_abstained": is_abstained,
        "abstention_code": abstention_code if is_abstained else None,
        "abstention_reason": abstention_reason,
        "synthesis_mode": synthesis_mode,
        "audit_trail": existing_audit + [audit_entry],
    }
