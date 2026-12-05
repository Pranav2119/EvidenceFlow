"""
verifier.py: Deterministic L1 Citation Existence and L2 Value-Presence & Proximity Verifier.
Performs pure Python checks (ZERO LLM calls) for:
  1. Citation Existence: Every cited chunk ID exists in retrieved context.
  2. Citation Completeness: Ungrounded statements with zero citations are caught.
  3. L1.5/L2 Value & Proximity Presence: Numeric parameters, units, and enum values cited
     in a claim actually exist in close proximity to the setting in the cited passage text.
  4. Unit Equivalence: Treats equivalent units identically (e.g. 1min == 60s, 1024kB == 1MB).
  5. Setting Association Check: Prevents multi-value chunk spoofing where a chunk mentions
     multiple numbers (e.g. 200 and 400) and the LLM cites the wrong one for a setting.
These are deterministic presence/binding checks, not independent semantic entailment.
"""

import re
from typing import Any, Dict, List, Optional, Set, Tuple, Union
from evidenceflow.state import EvidenceFlowState, Citation

RECOGNIZED_ENUM_VALUES = {
    "replica",
    "minimal",
    "logical",
    "scram-sha-256",
    "serializable",
    "repeatable read",
    "read committed",
    "read uncommitted",
}


def value_token_pattern(value: str) -> str:
    """Match a complete value without borrowing digits from signs or decimals."""
    return r"(?<![\w.+-])" + re.escape(value) + r"(?![\w+-]|[.,]\d)"


_EQUIV_UNIT_ALIASES = {
    "millisecond": "ms",
    "milliseconds": "ms",
    "second": "s",
    "seconds": "s",
    "minute": "min",
    "minutes": "min",
    "hour": "h",
    "hours": "h",
    "day": "d",
    "days": "d",
    "kilobyte": "kb",
    "kilobytes": "kb",
    "megabyte": "mb",
    "megabytes": "mb",
    "gigabyte": "gb",
    "gigabytes": "gb",
}

_UNIT_LONG_WORDS = {
    "ms": ("millisecond", "milliseconds"),
    "s": ("second", "seconds"),
    "min": ("minute", "minutes"),
}


def get_equivalent_quantities(val: str) -> Set[str]:
    """
    Expands a quantity string into its unit-normalized equivalents.
    Supports time conversions (ms, s, min) and memory conversions (kB, MB, GB),
    including full word forms such as 'milliseconds' and 'seconds'.
    """
    norm = val.strip().lower()
    variants = {
        norm,
        re.sub(r"([0-9])([a-z])", r"\1 \2", norm),
        re.sub(r"([0-9])\s+([a-z])", r"\1\2", norm),
    }

    # Match numeric quantity and unit
    m = re.match(r"^(\d+(?:\.\d+)?)\s*([a-z]+)$", norm)
    if m:
        num_str = m.group(1)
        num = float(num_str)
        raw_unit = m.group(2)
        unit = _EQUIV_UNIT_ALIASES.get(raw_unit, raw_unit)
        int_num = int(num) if num.is_integer() else None
        num_canon = str(int_num) if int_num is not None and "." not in num_str else num_str

        if unit != raw_unit:
            variants.update({f"{num_canon}{unit}", f"{num_canon} {unit}"})
        for word in _UNIT_LONG_WORDS.get(unit, ()):
            variants.add(f"{num_canon} {word}")

        # Time equivalences
        if unit == "min" and int_num is not None:
            secs = int_num * 60
            variants.update({
                f"{secs}s", f"{secs} s", f"{secs} second", f"{secs} seconds",
                f"{secs * 1000}ms", f"{secs * 1000} ms",
                f"{secs * 1000} millisecond", f"{secs * 1000} milliseconds",
            })
        elif unit == "s" and int_num is not None:
            ms = int_num * 1000
            variants.update({f"{ms}ms", f"{ms} ms", f"{ms} millisecond", f"{ms} milliseconds"})
            if int_num % 60 == 0:
                mins = int_num // 60
                variants.update({f"{mins}min", f"{mins} min", f"{mins} minute", f"{mins} minutes"})
        elif unit == "ms" and int_num is not None:
            if int_num % 1000 == 0:
                secs = int_num // 1000
                variants.update({f"{secs}s", f"{secs} s", f"{secs} second", f"{secs} seconds"})
                if secs % 60 == 0:
                    mins = secs // 60
                    variants.update({f"{mins}min", f"{mins} min", f"{mins} minute", f"{mins} minutes"})

        # Memory equivalences (Postgres base 1024)
        elif unit == "mb" and int_num is not None:
            kb = int_num * 1024
            variants.update({f"{kb}kb", f"{kb} kb"})
            if int_num % 1024 == 0:
                gb = int_num // 1024
                variants.update({f"{gb}gb", f"{gb} gb"})
        elif unit == "kb" and int_num is not None:
            if int_num % 1024 == 0:
                mb = int_num // 1024
                variants.update({f"{mb}mb", f"{mb} mb"})
        elif unit == "gb" and int_num is not None:
            mb = int_num * 1024
            variants.update({f"{mb}mb", f"{mb} mb"})

    return variants


def extract_claimed_values(statement: str) -> List[str]:
    """
    Extracts numeric quantities and configuration enum values from a claim statement.
    Does NOT extract everyday words ('true', 'yes', 'off' in prose) as claimed values.
    Only extracts boolean/state values when tied to a parameter name or 'default is' patterns [Rule f, j].
    Strips citation preambles and section references (e.g. 20.5., 20.10., E.16.2.) before extraction.
    """
    # Strip metadata before extracting values, rather than ignoring particular numbers.
    stmt_clean = re.sub(r"\[\^[^\]]+\]", "", statement)
    stmt_clean = re.sub(r"^\s*\d+[.)]\s+", "", stmt_clean, flags=re.MULTILINE)
    stmt_clean = re.sub(r"^According to PostgreSQL \d+ documentation on [^:]+:\s*", "", stmt_clean, flags=re.IGNORECASE)
    stmt_clean = re.sub(r"^In PostgreSQL \d+, [^:]+ is documented under [^.\n]+(?:\.|\n)+", "", stmt_clean, flags=re.IGNORECASE)
    # Strip Section N, Chapter N, Part N
    stmt_clean = re.sub(r"\b(?:section|chapter|part|reference|references|ref)\s+[A-Za-z0-9.]+\b\.?", "", stmt_clean, flags=re.IGNORECASE)
    # Strip parenthesized breadcrumbs containing section numbers e.g. (20.4. Resource Consumption)
    stmt_clean = re.sub(r"\((?:[A-Za-z]\.|\d+\.)[^)]*\)", "", stmt_clean)
    # Strip letter-prefixed appendix references like E.16.2. or A.1.
    stmt_clean = re.sub(r"\b[A-Za-z]\.\d+(?:\.\d+)*\.?", "", stmt_clean)
    # Strip multi-part sections with 2+ dots like 20.4.1 or 20.4.1.
    stmt_clean = re.sub(r"\b\d+\.\d+\.\d+(?:\.\d+)*\.?", "", stmt_clean)
    # Strip section numbers with trailing dot when followed by capitalized words (breadcrumbs) e.g. 20.5. Resource Consumption
    stmt_clean = re.sub(r"\b\d+\.\d+\.\s+(?=[A-Z])", "", stmt_clean)
    stmt_clean = re.sub(
        r"\b(?:postgres(?:ql)?|pg|version)\s*\d+(?:\.\d+)*\b", "", stmt_clean, flags=re.IGNORECASE,
    )
    stmt_clean = normalize_text(stmt_clean)
    stmt_lower = stmt_clean.lower()
    filtered = []

    # 1. Numeric quantities, including negative defaults while excluding hyphen-embedded identifiers (e.g. SCRAM-SHA-256).
    raw_nums = re.findall(
        r"(?<![a-z0-9_-])-?\d+(?:\.\d+)?\s*(?:ms|min|kB|MB|GB|TB|pages|bytes|rows|s|h|d)?\b",
        stmt_clean,
        re.IGNORECASE,
    )
    for n in raw_nums:
        filtered.append(n.strip().lower())

    # 2. Domain enum values (e.g., 'replica', 'logical', 'minimal')
    for enum_val in RECOGNIZED_ENUM_VALUES:
        if re.search(r"\b" + re.escape(enum_val) + r"\b", stmt_lower):
            filtered.append(enum_val)

    # 3. Explicit boolean / state assertions ONLY when tied to default or parameter pattern [Rule f, j]
    bool_states = re.findall(
        r"\b(?:defaults?\s+(?:value\s+)?(?:is|to|=|\:)|defaults?\s+to|\b[a-z][a-z0-9]*_[a-z0-9_]+\s+(?:is|set\s+to|=|defaults?\s+to))\s+(on|off|true|false)\b",
        stmt_lower,
    )
    for bs in bool_states:
        filtered.append(bs.lower())

    return list(dict.fromkeys(filtered))


def split_sentences_safely(text: str) -> List[Tuple[str, int]]:
    """
    Splits passage text into grammatical sentences preserving:
      - Floating point decimals (e.g. 4.0, 0.2, 1.5)
      - Negative numbers (-1, -100)
      - Common technical abbreviations (e.g., i.e., etc., vs.)
      - Paragraph boundaries
    Returns list of (sentence_text, start_char_index)
    """
    p_normalized = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    split_pattern = re.compile(
        r"(?:\n\s*\n+|(?<!\d)(?<!\be\.g)(?<!\bi\.e)(?<!\betc)(?<!\bvs)(?<!\bp)\.(?!\d)(?=\s+[A-Z0-9\-\"'\(\[]|\s*$)|[!?:;]+(?=\s+[A-Z0-9\-\"'\(\[]|\s*$))",
        re.IGNORECASE,
    )
    sentences = []
    last_end = 0
    for m in split_pattern.finditer(p_normalized):
        end = m.end()
        stmt = p_normalized[last_end:end].strip()
        if stmt:
            sentences.append((stmt, last_end))
        last_end = end
    tail = p_normalized[last_end:].strip()
    if tail:
        sentences.append((tail, last_end))
    return sentences


def split_answer_into_citation_statements(draft_answer: str) -> List[Tuple[str, List[str]]]:
    """
    Splits a draft response into individual factual statements, each bound to its cited chunk IDs.
    Handles:
      - Multiple sentences, each with its own [^citation]
      - Bullet points with citations
      - Multi-citation blocks like [^chunk1, ^chunk2]
      - Consecutive citation blocks like [^chunk1] [^chunk2]
    Returns:
      List of (statement_text, [cited_chunk_ids]); a substantive uncited tail has no IDs.
    """
    citation_pattern = re.compile(r"\[\^([^\]]+)\]")
    matches = list(citation_pattern.finditer(draft_answer))
    if not matches:
        return []

    # Group adjacent citations together if separated only by whitespace or punctuation
    grouped = []
    i = 0
    while i < len(matches):
        m = matches[i]
        cids = [c.strip().lstrip("^") for c in re.split(r"[,;\s]+", m.group(1)) if c.strip().lstrip("^")]
        start_idx = m.start()
        end_idx = m.end()
        j = i + 1
        while j < len(matches):
            between = draft_answer[end_idx:matches[j].start()]
            if not between.strip() or re.fullmatch(r"[,;\s]*", between):
                cids.extend([c.strip().lstrip("^") for c in re.split(r"[,;\s]+", matches[j].group(1)) if c.strip().lstrip("^")])
                end_idx = matches[j].end()
                j += 1
            else:
                break
        grouped.append((start_idx, end_idx, list(dict.fromkeys(cids))))
        i = j

    results = []
    last_end = 0
    for start_idx, end_idx, cids in grouped:
        raw_stmt = draft_answer[last_end:start_idx].strip()
        # Clean leading bullet markers, newlines, or sentence-separating punctuation
        raw_stmt = re.sub(r"^[.\n\r\t\-*#;,\s]+", "", raw_stmt).strip()
        results.append((raw_stmt, cids))
        last_end = end_idx

    tail = draft_answer[last_end:].strip()
    if any(character.isalnum() for character in tail):
        results.append((tail, []))

    return results



NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}

UNIT_MAP = {
    "millisecond": "ms", "milliseconds": "ms",
    "second": "s", "seconds": "s",
    "minute": "min", "minutes": "min",
    "hour": "h", "hours": "h",
    "day": "d", "days": "d",
    "megabyte": "mb", "megabytes": "mb", "mb": "mb",
    "gigabyte": "gb", "gigabytes": "gb", "gb": "gb",
    "kilobyte": "kb", "kilobytes": "kb", "kb": "kb",
}


def normalize_text(text: str) -> str:
    """
    Normalizes documentation text and claims:
      1. Collapses whitespace and line breaks.
      2. Maps number words + unit names (e.g. 'one second' -> '1s', 'five minutes' -> '5min').
      3. Collapses spaces in units (e.g. '80 mb' -> '80mb', '1 gb' -> '1gb').
      4. Strips parenthesis boundaries around tokens (e.g. '( 1s )' -> '1s').
      5. Converts standalone number words without merging counts into ordinary words.
    """
    t = re.sub(r"\s+", " ", text.lower()).strip()

    def replace_num_word_unit(m):
        num = NUMBER_WORDS.get(m.group(1), m.group(1))
        unit = UNIT_MAP.get(m.group(2), m.group(2))
        return f"{num}{unit}"

    num_pattern = "|".join(NUMBER_WORDS.keys())
    unit_pattern = "|".join(UNIT_MAP.keys())
    t = re.sub(rf"\b({num_pattern})\s+({unit_pattern})\b", replace_num_word_unit, t)
    t = re.sub(
        r"\b(\d+(?:\.\d+)?)\s*([a-z]+)\b",
        lambda m: f"{m.group(1)}{UNIT_MAP[m.group(2)]}" if m.group(2) in UNIT_MAP else m.group(0),
        t,
    )
    t = re.sub(rf"\b({num_pattern})\b", lambda m: NUMBER_WORDS[m.group(1)], t)
    t = re.sub(r"\(\s*([a-z0-9]+)\s*\)", r" \1 ", t)
    return re.sub(r"\s+", " ", t).strip()


def verify_statement_value_presence(
    statement: str,
    passage_content: str,
    answer_params: Optional[Set[str]] = None,
) -> Tuple[List[str], Optional[str]]:
    """
    Verifies that specific quantities, units, and enum states mentioned in the statement
    exist in the cited passage text within the same sentence as the claimed attribute
    (default / minimum / maximum / range).
    Respects setting boundaries in multi-setting chunks without fragile character distance.

    Returns:
        (missing_values, detail_error_message)
    """
    claimed_values = extract_claimed_values(statement)
    if not claimed_values:
        return [], None

    # Extract any snake_case parameter names present in the statement
    stmt_params = re.findall(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", statement.lower())

    # Bind each claimed value to the nearest attribute word in its own clause
    raw_clauses = re.split(r"[,;]|\b(?:and|but|while|whereas)\b", statement, flags=re.IGNORECASE)
    attr_keywords = {
        "default": [r"\bdefaults?\b"],
        "maximum": [r"\bmaximum\b", r"\bmax\b", r"\bupper\s+limit\b", r"\bupper\b"],
        "minimum": [r"\bminimum\b", r"\bmin\b", r"\blower\s+limit\b", r"\blower\b"],
        "range": [r"\brange\b", r"\bbetween\b", r"\bvalid\s+range\b"],
    }
    val_to_attr = {}
    for val in claimed_values:
        val_clean = val.lower().strip()
        equivs = get_equivalent_quantities(val_clean)
        equivs_norm = {normalize_text(e) for e in equivs}
        bound_attr = None
        for clause in raw_clauses:
            clause_norm = normalize_text(clause)
            has_val = any(re.search(value_token_pattern(e), clause_norm) for e in equivs_norm)
            if has_val:
                for attr_name, patterns in attr_keywords.items():
                    if any(re.search(pat, clause_norm) for pat in patterns):
                        bound_attr = attr_name
                        break
                if bound_attr:
                    break
        if not bound_attr:
            stmt_norm = normalize_text(statement)
            best_dist = float("inf")
            for attr_name, patterns in attr_keywords.items():
                for pat in patterns:
                    for m_attr in re.finditer(pat, stmt_norm):
                        for equivalent in equivs_norm:
                            for m_val in re.finditer(value_token_pattern(equivalent), stmt_norm):
                                dist = abs(m_val.start() - m_attr.start())
                                if dist < best_dist:
                                    best_dist = dist
                                    bound_attr = attr_name
        val_to_attr[val] = bound_attr

    # Find all setting parameter positions in the chunk
    chunk_params = []
    for m in re.finditer(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", passage_content.lower()):
        chunk_params.append((m.start(), m.group(0)))

    # Split into sentences preserving paragraph structure, decimals, and abbreviations [Rule j]
    sentence_tuples = split_sentences_safely(passage_content)
    raw_sentences = [s for s, _ in sentence_tuples]
    sentence_positions = [pos for _, pos in sentence_tuples]
    norm_sentences = [normalize_text(s) for s in raw_sentences]

    missing_values = []
    for val in claimed_values:
        equiv_candidates = get_equivalent_quantities(val)
        norm_candidates = {normalize_text(c) for c in equiv_candidates}

        # Find sentences containing the claimed value (or any equivalent variant)
        matching_sentences = []
        for raw_s, norm_s, pos in zip(raw_sentences, norm_sentences, sentence_positions):
            has_val = any(
                re.search(value_token_pattern(c), norm_s)
                for c in norm_candidates
            )
            if has_val:
                # Find active parameter heading for this sentence
                active_p = None
                if chunk_params:
                    preceding = [p for p_pos, p in chunk_params if p_pos <= pos + 50]
                    if preceding:
                        active_p = preceding[-1]
                matching_sentences.append((raw_s, norm_s, active_p))

        if not matching_sentences:
            missing_values.append(val)
            continue

        # Check primary setting of the chunk if declared
        primary_m = re.search(r"Parameter:\s*([a-z0-9_]+)", passage_content, re.IGNORECASE)
        primary_chunk_setting = primary_m.group(1).lower() if primary_m else None

        defined_chunk_params = {
            m.lower()
            for m in re.findall(
                r"(?:parameter:\s*|\b)([a-z][a-z0-9]*_[a-z0-9_]+)\s*\(\s*(?:integer|real|boolean|enum|string|floating\s+point)",
                passage_content,
                re.IGNORECASE,
            )
        }
        if primary_chunk_setting:
            defined_chunk_params.add(primary_chunk_setting)

        if primary_chunk_setting and any(
            re.search(r"\b" + re.escape(primary_chunk_setting) + r"\b", p) for p in stmt_params
        ):
            target_p = primary_chunk_setting
        elif stmt_params:
            target_p = stmt_params[0]
        else:
            target_p = None

        # Allow explanatory prose mentions of another setting in single-setting chunks
        # (e.g. autovacuum_vacuum_cost_limit referencing vacuum_cost_limit) when the answer
        # context is about primary_chunk_setting and target_p is not claimed as the subject.
        is_single_setting_chunk = bool(primary_chunk_setting and len(defined_chunk_params) <= 1)
        context_has_primary = bool(primary_chunk_setting and answer_params and primary_chunk_setting in answer_params)
        target_explicitly_claimed = bool(
            target_p
            and re.search(
                rf"\b{re.escape(target_p)}\s+(?:defaults?\s+to|default\s+(?:value\s+)?is|is\s+set\s+to|=)",
                statement,
                re.IGNORECASE,
            )
        )

        # In multi-setting chunks: ensure value belongs to the claimed setting.
        # Single-setting chunks (where target_p is the primary chunk setting) do not fail
        # when other parameters are mentioned in explanatory prose [Rule j].
        if target_p and not (primary_chunk_setting and target_p == primary_chunk_setting):
            if not (is_single_setting_chunk and context_has_primary and not target_explicitly_claimed):
                if chunk_params and len(set(p for _, p in chunk_params)) > 1:
                    setting_matched = any(
                        active_p == target_p
                        for _, _, active_p in matching_sentences
                        if active_p
                    )
                    if not setting_matched:
                        active_p_found = matching_sentences[0][2] or "another setting"
                        return (
                            [val],
                            f"Value '{val}' appears in passage, but belongs to setting '{active_p_found}', not '{target_p}'.",
                        )

        # If value is bound to an attribute (e.g. default / max / min / range),
        # verify that at least one sentence containing the value contains that attribute
        val_attr = val_to_attr.get(val)
        if val_attr:
            attr_patterns = {
                "default": [r"\bdefaults?\b"],
                "maximum": [r"\bmaximum\b", r"\bmax\b", r"\bupper\s+limit\b"],
                "minimum": [r"\bminimum\b", r"\bmin\b", r"\blower\s+limit\b"],
                "range": [r"\brange\b", r"\bbetween\b", r"\bto\b"],
            }
            patterns = attr_patterns[val_attr]
            attr_matched = any(
                any(re.search(pat, norm_s) for pat in patterns)
                for _, norm_s, _ in matching_sentences
            )
            if not attr_matched:
                return (
                    [val],
                    f"Value '{val}' appears in passage, but does not match claimed attribute '{val_attr}'.",
                )

    if missing_values:
        return missing_values, f"Values {missing_values} do not appear in cited passage."
    return [], None


def verifier_node(state: EvidenceFlowState) -> Dict[str, Any]:
    """
    LangGraph node: Deterministic citation existence and value-presence check.
    Fails L1/L2 verification if:
      - Any cited chunk is hallucinated (not retrieved) -> FAKE_CITATION
      - The answer makes claims with zero citations -> FAKE_CITATION
      - A numeric or configuration value in a claim does not appear in the source passage -> VALUE_MISMATCH
      - A numeric value belongs to a different setting in the same chunk -> VALUE_MISMATCH
    """
    draft_answer = state.draft_answer
    citations = list(state.citations)
    passages = list(state.retrieved_passages)
    is_abstained = state.is_abstained
    abstention_reason = state.abstention_reason
    existing_audit = list(state.audit_trail)

    # If already abstained by upstream guardrails, pass through
    if is_abstained:
        audit_entry = {
            "node": "verifier",
            "action": "passed_through_abstention",
            "l1_passed": True,
            "reason": abstention_reason,
        }
        return {
            "l1_passed": True,
            "is_abstained": True,
            "abstention_code": state.abstention_code,
            "abstention_reason": abstention_reason,
            "audit_trail": existing_audit + [audit_entry],
        }

    # Extract all citation markers [^chunk_id] in the draft answer, normalizing multi-citations
    raw_citation_blocks = re.findall(r"\[\^([^\]]+)\]", draft_answer)
    cited_chunk_ids = []
    for block in raw_citation_blocks:
        parts = re.split(r"[,;\s]+", block)
        for part in parts:
            clean_cid = part.lstrip("^").strip()
            if clean_cid:
                cited_chunk_ids.append(clean_cid)

    passage_map = {p["chunk_id"]: p.get("content", "") for p in passages}
    retrieved_chunk_ids = set(passage_map.keys())

    # Failure Mode 1: Answer has no citations at all
    if not cited_chunk_ids:
        fail_reason = "L1 Failed: Answer contains ungrounded statements with zero citations."
        audit_entry = {
            "node": "verifier",
            "action": "l1_failed_no_citations",
            "code": "FAKE_CITATION",
            "l1_passed": False,
        }
        return {
            "l1_passed": False,
            "is_abstained": True,
            "abstention_code": "FAKE_CITATION",
            "abstention_reason": fail_reason,
            "audit_trail": existing_audit + [audit_entry],
        }

    # Failure Mode 2: Hallucinated citations (cited chunk was NOT in retrieved_passages)
    hallucinated_ids = [cid for cid in cited_chunk_ids if cid not in retrieved_chunk_ids]
    if hallucinated_ids:
        fail_reason = f"L1 Failed: Hallucinated citation(s) not in retrieved evidence: {hallucinated_ids}"
        audit_entry = {
            "node": "verifier",
            "action": "l1_failed_hallucinated_citations",
            "code": "FAKE_CITATION",
            "hallucinated": hallucinated_ids,
            "l1_passed": False,
        }
        return {
            "l1_passed": False,
            "is_abstained": True,
            "abstention_code": "FAKE_CITATION",
            "abstention_reason": fail_reason,
            "audit_trail": existing_audit + [audit_entry],
        }

    # Failure Mode 3 (L1.5 & L2): Per-Citation Value & Proximity Presence Verification
    answer_params = set(re.findall(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", draft_answer.lower()))
    from evidenceflow.verification.typed_facts import _polarity_contradiction, detect_modality

    def _fail_value_mismatch(
        cid: str,
        stmt_text: str,
        missing: List[str],
        err_detail: Optional[str],
    ) -> Dict[str, Any]:
        fail_reason = f"L1.5/L2 Value Verification Failed: {err_detail or missing} in source passage '{cid}'."
        audit_entry = {
            "node": "verifier",
            "action": "l2_failed_value_mismatch",
            "code": "VALUE_MISMATCH",
            "chunk_id": cid,
            "statement": stmt_text,
            "missing_values": missing,
            "detail": err_detail,
            "l1_passed": False,
        }
        return {
            "l1_passed": False,
            "is_abstained": True,
            "abstention_code": "VALUE_MISMATCH",
            "abstention_reason": fail_reason,
            "audit_trail": existing_audit + [audit_entry],
        }

    def _check_semantic_consistency(stmt_text: str, cid: str) -> Optional[str]:
        passage_content = passage_map.get(cid, "")
        if not passage_content:
            return None
        pol_err = _polarity_contradiction(stmt_text, passage_content)
        if pol_err:
            return f"Typed polarity check failed ({pol_err})"
        if detect_modality(stmt_text) == "fixed" and detect_modality(passage_content) == "typical":
            return "Claim asserts fixed/unconditional modality against typical/variable evidence"
        return None

    statements = split_answer_into_citation_statements(draft_answer)
    for stmt_text, clause_cids in statements:
        if not stmt_text:
            continue

        if not clause_cids:
            fail_reason = "L1 Failed: Answer contains uncited text after its final citation."
            return {
                "l1_passed": False,
                "is_abstained": True,
                "abstention_code": "FAKE_CITATION",
                "abstention_reason": fail_reason,
                "audit_trail": existing_audit + [{
                    "node": "verifier",
                    "action": "l1_failed_uncited_text",
                    "code": "FAKE_CITATION",
                    "statement": stmt_text,
                    "l1_passed": False,
                }],
            }

        if len(clause_cids) == 1:
            cid = clause_cids[0]
            passage_content = passage_map.get(cid, "")
            missing, err_detail = verify_statement_value_presence(
                stmt_text, passage_content, answer_params=answer_params
            )
            if missing or err_detail:
                return _fail_value_mismatch(cid, stmt_text, missing, err_detail)
            sem_err = _check_semantic_consistency(stmt_text, cid)
            if sem_err:
                return _fail_value_mismatch(cid, stmt_text, [], sem_err)
        else:
            # Multi-chunk citation: e.g. [^chunk1, ^chunk2]
            stmt_lower = stmt_text.lower()
            cid_target_names: Dict[str, str] = {}
            targeted_cids = []
            for cid in clause_cids:
                passage_content = passage_map.get(cid, "")
                m = re.search(r"Parameter:\s*([a-z0-9_]+)", passage_content, re.IGNORECASE)
                target_name = m.group(1).lower() if m else ""
                if not target_name:
                    parts = re.findall(r"[a-z0-9]+", cid.lower())
                    target_name = parts[-1] if parts else ""
                cid_target_names[cid] = target_name
                if target_name and re.search(r"\b" + re.escape(target_name) + r"\b", stmt_lower):
                    targeted_cids.append(cid)

            # If specific chunks were targeted by exact parameter boundary, verify those first
            # (e.g. fsync statement citing [fsync, wal_sync_method], or autovacuum_vacuum_cost_limit vs vacuum_cost_limit)
            cids_to_verify = targeted_cids if targeted_cids else clause_cids

            if len(cids_to_verify) == 1:
                cid = cids_to_verify[0]
                missing, err_detail = verify_statement_value_presence(
                    stmt_text, passage_map.get(cid, ""), answer_params=answer_params
                )
                if missing or err_detail:
                    return _fail_value_mismatch(cid, stmt_text, missing, err_detail)
            else:
                # Multiple chunks cited together: evaluate each value-bearing clause against
                # the cited chunks whose setting name appears in that clause (requiring all
                # targeted chunks in the clause to support the claimed value).
                sub_clauses = [
                    c.strip()
                    for c in re.split(r"[;.]|\b(?:while|whereas|but)\b|,", stmt_text, flags=re.IGNORECASE)
                    if c.strip() and extract_claimed_values(c)
                ]
                if not sub_clauses:
                    for cid in cids_to_verify:
                        missing, err_detail = verify_statement_value_presence(
                            stmt_text, passage_map.get(cid, ""), answer_params=answer_params
                        )
                        if missing or err_detail:
                            return _fail_value_mismatch(cid, stmt_text, missing, err_detail)
                else:
                    for sub_clause in sub_clauses:
                        sub_lower = sub_clause.lower()
                        clause_targets = [
                            cid for cid in cids_to_verify
                            if cid_target_names.get(cid)
                            and re.search(r"\b" + re.escape(cid_target_names[cid]) + r"\b", sub_lower)
                        ]
                        if clause_targets:
                            for cid in clause_targets:
                                missing, err_detail = verify_statement_value_presence(
                                    sub_clause, passage_map.get(cid, ""), answer_params=answer_params
                                )
                                if missing or err_detail:
                                    return _fail_value_mismatch(cid, sub_clause, missing, err_detail)
                        elif len(sub_clauses) == 1:
                            for cid in cids_to_verify:
                                missing, err_detail = verify_statement_value_presence(
                                    sub_clause, passage_map.get(cid, ""), answer_params=answer_params
                                )
                                if missing or err_detail:
                                    return _fail_value_mismatch(cid, sub_clause, missing, err_detail)
                        else:
                            clause_results = [
                                (cid, *verify_statement_value_presence(sub_clause, passage_map.get(cid, ""), answer_params=answer_params))
                                for cid in cids_to_verify
                            ]
                            if not any(not m and not e for _, m, e in clause_results):
                                cid, missing, err_detail = clause_results[0]
                                return _fail_value_mismatch(cid, sub_clause, missing, err_detail)

    # Mark Citations as verified
    passage_hashes = {
        (p.get("chunk_id") or p.get("id")): (p.get("sha256") or p.get("chunk_hash"))
        for p in passages
    }
    updated_citations: List[Union[Citation, Dict[str, Any]]] = []
    for c in citations:
        if isinstance(c, Citation):
            is_valid = c.chunk_id in retrieved_chunk_ids
            c_hash = c.chunk_hash or passage_hashes.get(c.chunk_id)
            updated_citations.append(c.model_copy(update={"is_verified": is_valid, "chunk_hash": c_hash}))
        else:
            c_copy = dict(c)
            cid = c_copy.get("chunk_id")
            if cid in retrieved_chunk_ids:
                c_copy["is_verified"] = True
            if not c_copy.get("chunk_hash") and cid in passage_hashes:
                c_copy["chunk_hash"] = passage_hashes[cid]
            updated_citations.append(c_copy)

    audit_entry = {
        "node": "verifier",
        "action": "l1_passed",
        "l1_passed": True,
        "verified_citations_count": len(updated_citations),
    }

    return {
        "l1_passed": True,
        "is_abstained": False,
        "abstention_code": None,
        "abstention_reason": None,
        "citations": updated_citations,
        "audit_trail": existing_audit + [audit_entry],
    }
