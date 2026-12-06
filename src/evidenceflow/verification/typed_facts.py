"""
typed_facts.py: Typed L1.5 claim decomposition, Decimal unit arithmetic,
sentinel preservation, modality/qualifier checks, and span-bound fact verification.
"""

from decimal import Decimal, InvalidOperation
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from evidenceflow.verification.contracts import (
    Claim,
    ClaimAttribute,
    ClaimModality,
    ClaimVerificationResult,
    ComparisonOp,
    EvidenceRef,
    PgVersion,
)

# Canonical unit scaling factors to base units (ms for time, bytes for memory)
TIME_UNIT_SCALE: Dict[str, Decimal] = {
    "ms": Decimal("1"),
    "s": Decimal("1000"),
    "sec": Decimal("1000"),
    "secs": Decimal("1000"),
    "second": Decimal("1000"),
    "seconds": Decimal("1000"),
    "min": Decimal("60000"),
    "m": Decimal("60000"),
    "minute": Decimal("60000"),
    "minutes": Decimal("60000"),
    "h": Decimal("3600000"),
    "hr": Decimal("3600000"),
    "hour": Decimal("3600000"),
    "hours": Decimal("3600000"),
    "d": Decimal("86400000"),
    "day": Decimal("86400000"),
    "days": Decimal("86400000"),
}

MEMORY_UNIT_SCALE: Dict[str, Decimal] = {
    "b": Decimal("1"),
    "byte": Decimal("1"),
    "bytes": Decimal("1"),
    "kb": Decimal("1024"),
    "kilobyte": Decimal("1024"),
    "kilobytes": Decimal("1024"),
    "mb": Decimal(str(1024**2)),
    "megabyte": Decimal(str(1024**2)),
    "megabytes": Decimal(str(1024**2)),
    "gb": Decimal(str(1024**3)),
    "gigabyte": Decimal(str(1024**3)),
    "gigabytes": Decimal(str(1024**3)),
    "tb": Decimal(str(1024**4)),
    "terabyte": Decimal(str(1024**4)),
    "terabytes": Decimal(str(1024**4)),
}

COUNT_UNITS: Set[str] = {"pages", "page", "rows", "row", "connections", "connection", "workers", "worker"}

SENTINEL_VALUES: Set[Decimal] = {Decimal("-1"), Decimal("0")}

FIXED_MODALITY_RE = re.compile(
    r"\b(?:always|every\s+connection|every\s+case|unconditionally|fixed\s+at|never\s+varies)\b",
    re.IGNORECASE,
)
TYPICAL_MODALITY_RE = re.compile(
    r"\b(?:typically|usually|normally|approximately|about|may\s+vary|depends\s+on|subject\s+to)\b",
    re.IGNORECASE,
)
CONDITIONAL_MARKERS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("kernel_limit", re.compile(r"\b(?:kernel|shmmax|shared\s+memory\s+limit|system\s+limit)\b", re.IGNORECASE)),
    ("server_restart", re.compile(r"\b(?:only\s+be\s+set\s+at\s+server\s+start|requires?\s+(?:a\s+)?(?:server\s+)?restart)\b", re.IGNORECASE)),
    ("superuser_only", re.compile(r"\b(?:only\s+superusers?\s+can\s+change|requires?\s+superuser)\b", re.IGNORECASE)),
)
NEGATION_RE = re.compile(
    r"\b(?:not|never|cannot|can't|won't|without|no\s+longer|does\s+not|do\s+not|is\s+not|are\s+not)\b",
    re.IGNORECASE,
)


def parse_decimal_quantity(raw: str) -> Tuple[Optional[Decimal], Optional[str], bool]:
    """
    Parses a quantity string like '128MB', '4.0', '-1', '1 min' into (Decimal, normalized_unit, unit_recognized).
    """
    cleaned = raw.strip()
    m = re.match(r"^(-?\d+(?:\.\d+)?)\s*([a-zA-Z]*)$", cleaned)
    if not m:
        return None, None, False
    try:
        dec = Decimal(m.group(1))
    except InvalidOperation:
        return None, None, False
    unit = m.group(2).lower() if m.group(2) else None
    if unit is None:
        return dec, None, True
    if unit in TIME_UNIT_SCALE or unit in MEMORY_UNIT_SCALE or unit in COUNT_UNITS:
        return dec, unit, True
    return dec, unit, False


def _unit_family_and_scale(unit: Optional[str]) -> Tuple[str, Decimal]:
    if unit is None:
        return "scalar", Decimal("1")
    u = unit.lower()
    if u in TIME_UNIT_SCALE:
        return "time", TIME_UNIT_SCALE[u]
    if u in MEMORY_UNIT_SCALE:
        return "memory", MEMORY_UNIT_SCALE[u]
    if u in COUNT_UNITS:
        return "count", Decimal("1")
    return "unknown", Decimal("1")


def values_equivalent_decimal(
    claim_val: Decimal,
    claim_unit: Optional[str],
    ev_val: Decimal,
    ev_unit: Optional[str],
) -> Tuple[bool, Optional[str]]:
    """
    Exact Decimal comparison preserving special sentinels (-1, 0) and unit families.
    Returns (is_match, error_code).
    """
    # Special sentinels preserve their exact signed identity and never coerce across units
    if claim_val in SENTINEL_VALUES or ev_val in SENTINEL_VALUES:
        if claim_val != ev_val:
            return False, "SENTINEL_MISMATCH"
        if (claim_unit or None) != (ev_unit or None) and (claim_unit and ev_unit):
            c_fam, _ = _unit_family_and_scale(claim_unit)
            e_fam, _ = _unit_family_and_scale(ev_unit)
            if c_fam != e_fam:
                return False, "UNIT_MISMATCH"
        return True, None

    c_fam, c_scale = _unit_family_and_scale(claim_unit)
    e_fam, e_scale = _unit_family_and_scale(ev_unit)

    if c_fam == "unknown" or e_fam == "unknown":
        return False, "UNKNOWN_UNIT"

    if c_fam != e_fam:
        # Allow unitless count to match count unit (e.g. '100' vs '100 connections')
        if {c_fam, e_fam} == {"scalar", "count"}:
            return (claim_val == ev_val, None if claim_val == ev_val else "VALUE_MISMATCH")
        return False, "UNIT_MISMATCH"

    if (claim_val * c_scale) == (ev_val * e_scale):
        return True, None
    return False, "VALUE_MISMATCH"


def detect_modality(text: str) -> ClaimModality:
    if FIXED_MODALITY_RE.search(text):
        return "fixed"
    if TYPICAL_MODALITY_RE.search(text):
        return "typical"
    if re.search(r"\b(?:if|when|unless|provided\s+that|depending\s+on)\b", text, re.IGNORECASE):
        return "conditional"
    return "unspecified"


def detect_comparison_op(text: str) -> Optional[ComparisonOp]:
    t = text.lower()
    if re.search(r"(?:<=|\bat\s+most\b|\bno\s+more\s+than\b|\bup\s+to\b)", t):
        return "lte"
    if re.search(r"(?:>=|\bat\s+least\b|\bno\s+less\s+than\b)", t):
        return "gte"
    if re.search(r"(?:<|\bless\s+than\b|\bbelow\b|\bsmaller\s+than\b)", t):
        return "lt"
    if re.search(r"(?:>|\bgreater\s+than\b|\bmore\s+than\b|\babove\b|\blarger\s+than\b)", t):
        return "gt"
    return None


def detect_attribute(text: str) -> Optional[ClaimAttribute]:
    t = text.lower()
    if re.search(r"\bdefaults?\b", t):
        return "default"
    if re.search(r"\b(?:maximum|max|upper\s+limit)\b", t):
        return "max"
    if re.search(r"\b(?:minimum|min|lower\s+limit)\b", t):
        return "min"
    if re.search(r"\b(?:range|between|valid\s+range)\b", t):
        return "range"
    if re.search(r"\b(?:restart|reload|change|set|behavior|enum)\b", t):
        return "behavior"
    return None


def _extract_conditions(text: str) -> List[str]:
    found = []
    for label, pattern in CONDITIONAL_MARKERS:
        if pattern.search(text):
            found.append(label)
    return found


def _polarity_contradiction(claim_text: str, evidence_text: str) -> Optional[str]:
    """Detects direct polarity or comparison-direction contradictions per evidence sentence."""
    c_low = claim_text.lower()
    ev_sentences = [
        s.strip().lower()
        for s in re.split(r"(?<=[.!?])\s+|\n+", evidence_text)
        if s.strip()
    ] or [evidence_text.lower()]

    # 1. Restart / runtime change polarity against restart-specific evidence sentences
    if re.search(r"\brestart\b", c_low):
        restart_sents = [s for s in ev_sentences if re.search(r"\brestart\b|\bserver\s+start\b", s)]
        if restart_sents:
            c_no_restart = bool(re.search(r"\b(?:without|no|never|not\s+require|does\s+not\s+require)\b[^.]{0,30}\brestart\b|\brestart\b[^.]{0,20}\bnot\s+required\b", c_low))
            c_requires_restart = bool(re.search(r"\b(?:requires?\s+(?:a\s+)?(?:server\s+)?restart|only\s+be\s+set\s+at\s+server\s+start)\b", c_low)) and not c_no_restart
            e_requires_restart = any(re.search(r"\b(?:requires?\s+(?:a\s+)?(?:server\s+)?restart|only\s+be\s+set\s+at\s+server\s+start)\b", s) for s in restart_sents)
            e_no_restart = any(re.search(r"\b(?:without\s+(?:a\s+)?(?:server\s+)?restart|does\s+not\s+require\s+(?:a\s+)?restart)\b", s) for s in restart_sents)
            if (c_no_restart and e_requires_restart and not e_no_restart) or (c_requires_restart and e_no_restart and not e_requires_restart):
                return "NEGATION_CONTRADICTION"

    # 2. Per-sentence verb negation check: inspect local negation cues modifying that verb
    _neg_cue = r"(?:not|never|no|cannot|can't|won't|don't|doesn't|didn't|isn't|aren't|wasn't|weren't)"
    _verb_forms = {
        "enables": r"(?:enables?|enabled)",
        "disables": r"(?:disables?|disabled)",
        "allows": r"(?:allows?|allowed)",
        "supports": r"(?:supports?|supported)",
        "requires": r"(?:requires?|required)",
        "changed": r"(?:changed|change)",
    }
    for form_pat in _verb_forms.values():
        if re.search(rf"\b{form_pat}\b", c_low):
            c_verb_neg = bool(re.search(rf"\b{_neg_cue}\b(?:\s+\w+){{0,3}}\s+{form_pat}\b", c_low))
            matching_ev = [s for s in ev_sentences if re.search(rf"\b{form_pat}\b", s)]
            if matching_ev and all(
                bool(re.search(rf"\b{_neg_cue}\b(?:\s+\w+){{0,3}}\s+{form_pat}\b", s)) != c_verb_neg
                for s in matching_ev
            ):
                return "NEGATION_CONTRADICTION"

    # 3. Comparison inversion against evidence sentences sharing a comparison operator
    c_op = detect_comparison_op(c_low)
    if c_op:
        opposite_pairs = {("lt", "gt"), ("gt", "lt"), ("lt", "gte"), ("gte", "lt"), ("lte", "gt"), ("gt", "lte"), ("lte", "gte"), ("gte", "lte")}
        ev_ops = [detect_comparison_op(s) for s in ev_sentences if detect_comparison_op(s)]
        if ev_ops and any((c_op, e_op) in opposite_pairs for e_op in ev_ops) and c_op not in ev_ops:
            return "COMPARISON_INVERSION"

    return None


def check_typed_facts(
    claim: Claim,
    passages: Sequence[Dict[str, Any]],
    expected_version: Optional[str] = None,
) -> ClaimVerificationResult:
    """
    Verifies an atomic typed Claim against its cited EvidenceRef spans.
    Enforces version consistency, span bounds, hash match, entity binding,
    Decimal value/unit equivalence, sentinel semantics, polarity, and modality/qualifiers.
    """
    checks: Dict[str, bool] = {}
    passage_by_id = {(p.get("chunk_id") or p.get("id")): p for p in passages}

    if expected_version and claim.pg_version != expected_version:
        return ClaimVerificationResult(
            claim_id=claim.claim_id,
            passed=False,
            code="VERSION_MISMATCH",
            reason=f"Claim version '{claim.pg_version}' does not match expected scope '{expected_version}'.",
            checks={"version_scope": False},
        )

    resolved_spans: List[Tuple[EvidenceRef, Dict[str, Any], str]] = []
    for ref in claim.evidence:
        if ref.pg_version != claim.pg_version:
            return ClaimVerificationResult(
                claim_id=claim.claim_id,
                passed=False,
                code="VERSION_MISMATCH",
                reason=f"EvidenceRef '{ref.chunk_id}' version '{ref.pg_version}' mismatches claim version '{claim.pg_version}'.",
                checks={"version_scope": False},
            )
        passage = passage_by_id.get(ref.chunk_id)
        if not passage:
            return ClaimVerificationResult(
                claim_id=claim.claim_id,
                passed=False,
                code="FAKE_CITATION",
                reason=f"Cited chunk '{ref.chunk_id}' not found in retrieved passages.",
                checks={"citation_exists": False},
            )
        p_ver = str(passage.get("version") or ref.pg_version)
        if p_ver != claim.pg_version:
            return ClaimVerificationResult(
                claim_id=claim.claim_id,
                passed=False,
                code="VERSION_MISMATCH",
                reason=f"Passage '{ref.chunk_id}' version '{p_ver}' mismatches claim version '{claim.pg_version}'.",
                checks={"version_scope": False},
            )
        p_hash = passage.get("sha256") or passage.get("chunk_hash")
        if p_hash and ref.content_hash != p_hash:
            return ClaimVerificationResult(
                claim_id=claim.claim_id,
                passed=False,
                code="HASH_MISMATCH",
                reason=f"Content hash mismatch for '{ref.chunk_id}'.",
                checks={"hash_match": False},
            )
        content = passage.get("content", "")
        try:
            span_text = ref.resolve_span(content)
        except ValueError as exc:
            return ClaimVerificationResult(
                claim_id=claim.claim_id,
                passed=False,
                code="INVALID_SPAN",
                reason=str(exc),
                checks={"span_bounds": False},
            )
        resolved_spans.append((ref, passage, span_text))

    checks["version_scope"] = True
    checks["citation_exists"] = True
    checks["span_bounds"] = True

    combined_span_text = " ".join(span for _, _, span in resolved_spans)

    # Entity binding check
    if claim.entity:
        ent = claim.entity.lower()
        ent_matched = any(
            re.search(rf"\b{re.escape(ent)}\b", span.lower())
            or re.search(rf"\b{re.escape(ent)}\b", (p.get("title") or "").lower())
            or re.search(rf"Parameter:\s*{re.escape(ent)}\b", (p.get("content") or ""), re.IGNORECASE)
            for _, p, span in resolved_spans
        )
        if not ent_matched:
            return ClaimVerificationResult(
                claim_id=claim.claim_id,
                passed=False,
                code="WRONG_SUBJECT",
                reason=f"Claim entity '{claim.entity}' is not supported by cited evidence.",
                checks={**checks, "entity_match": False},
            )
    checks["entity_match"] = True

    # Polarity & comparison inversion check
    polarity_err = _polarity_contradiction(claim.text, combined_span_text)
    if polarity_err:
        return ClaimVerificationResult(
            claim_id=claim.claim_id,
            passed=False,
            code=polarity_err,
            reason=f"Claim polarity/comparison contradicts cited evidence ({polarity_err}).",
            checks={**checks, "polarity": False},
        )
    if claim.negated and not NEGATION_RE.search(combined_span_text):
        # Allow semantic negative cues like 'without restart' / 'disables'
        if not re.search(r"\b(?:disables?|disabled|without)\b", combined_span_text, re.IGNORECASE):
            return ClaimVerificationResult(
                claim_id=claim.claim_id,
                passed=False,
                code="NEGATION_CONTRADICTION",
                reason="Negated claim lacks negative support in cited evidence span.",
                checks={**checks, "polarity": False},
            )
    checks["polarity"] = True

    # Modality & required qualifier preservation
    ev_modality = detect_modality(combined_span_text)
    ev_conditions = _extract_conditions(combined_span_text)
    if claim.modality == "fixed" and ev_modality in {"typical", "conditional"}:
        return ClaimVerificationResult(
            claim_id=claim.claim_id,
            passed=False,
            code="MODALITY_MISMATCH",
            reason=f"Claim asserts fixed/unconditional modality, but evidence is '{ev_modality}'.",
            checks={**checks, "modality": False},
        )
    if ev_conditions:
        claim_conditions = set(claim.conditions) | set(_extract_conditions(claim.text))
        if ev_modality == "typical" or claim.modality == "fixed" or claim.attribute == "default":
            missing_conds = [c for c in ev_conditions if c not in claim_conditions]
            if missing_conds and claim.attribute == "default" and not TYPICAL_MODALITY_RE.search(claim.text):
                return ClaimVerificationResult(
                    claim_id=claim.claim_id,
                    passed=False,
                    code="MISSING_QUALIFIER",
                    reason=f"Evidence includes required condition(s) {missing_conds} omitted by claim.",
                    checks={**checks, "qualifiers": False},
                )
    checks["modality"] = True
    checks["qualifiers"] = True

    # Numeric/Decimal value & attribute verification
    if claim.value is not None:
        # Verify unit validity first
        if claim.unit:
            _, _, unit_ok = parse_decimal_quantity(f"1{claim.unit}")
            if not unit_ok:
                return ClaimVerificationResult(
                    claim_id=claim.claim_id,
                    passed=False,
                    code="UNKNOWN_UNIT",
                    reason=f"Unsupported or unknown unit '{claim.unit}'.",
                    checks={**checks, "value_match": False},
                )

        ev_quantities = re.findall(
            r"(?<![a-z0-9_])(-?\d+(?:\.\d+)?)\s*([a-zA-Z]*)\b",
            combined_span_text,
        )
        matched_any = False
        last_err = "VALUE_MISMATCH"
        for raw_num, raw_unit in ev_quantities:
            ev_dec, ev_norm_unit, unit_ok = parse_decimal_quantity(f"{raw_num}{raw_unit}")
            if ev_dec is None or not unit_ok:
                continue
            ok, err_code = values_equivalent_decimal(claim.value, claim.unit, ev_dec, ev_norm_unit)
            if ok:
                matched_any = True
                break
            if err_code:
                last_err = err_code

        if not matched_any:
            return ClaimVerificationResult(
                claim_id=claim.claim_id,
                passed=False,
                code=last_err,
                reason=f"Claim value '{claim.value}{claim.unit or ''}' not matched in evidence ({last_err}).",
                checks={**checks, "value_match": False},
            )

        if claim.attribute in {"default", "min", "max", "range"}:
            ev_attr = detect_attribute(combined_span_text)
            if ev_attr and ev_attr != claim.attribute:
                return ClaimVerificationResult(
                    claim_id=claim.claim_id,
                    passed=False,
                    code="ATTRIBUTE_MISMATCH",
                    reason=f"Claim asserts '{claim.attribute}', but cited span expresses '{ev_attr}'.",
                    checks={**checks, "attribute_match": False},
                )
    checks["value_match"] = True
    checks["attribute_match"] = True

    return ClaimVerificationResult(
        claim_id=claim.claim_id,
        passed=True,
        code="VERIFIED",
        reason="All typed claim checks passed.",
        checks=checks,
    )


def decompose_and_bind(
    draft_answer: str,
    passages: Sequence[Dict[str, Any]],
    pg_version: PgVersion,
) -> Tuple[List[Claim], List[str]]:
    """
    Decomposes draft_answer into citation-bound Claim contracts and returns
    (claims, uncited_segments) so callers can enforce complete claim coverage.
    """
    from evidenceflow.graph.nodes.verifier import (
        extract_claimed_values,
        split_answer_into_citation_statements,
    )

    passage_by_id = {(p.get("chunk_id") or p.get("id")): p for p in passages}
    statements = split_answer_into_citation_statements(draft_answer)
    if not statements and draft_answer.strip():
        return [], [draft_answer.strip()]

    claims: List[Claim] = []
    uncited_segments: List[str] = []

    for idx, (stmt_text, cids) in enumerate(statements, start=1):
        if not stmt_text:
            continue
        if not cids:
            cleaned_uncited = re.sub(r"^[.\s]+", "", stmt_text).strip()
            if cleaned_uncited:
                uncited_segments.append(cleaned_uncited)
            continue

        refs: List[EvidenceRef] = []
        for cid in cids:
            p = passage_by_id.get(cid)
            if not p:
                uncited_segments.append(f"{stmt_text} [missing:{cid}]")
                continue
            content = p.get("content", "")
            if not content:
                uncited_segments.append(f"{stmt_text} [empty:{cid}]")
                continue
            refs.append(
                EvidenceRef(
                    chunk_id=cid,
                    pg_version=str(p.get("version") or pg_version),  # type: ignore[arg-type]
                    content_hash=p.get("sha256") or p.get("chunk_hash") or "unindexed",
                    start=0,
                    end=len(content),
                )
            )
        if not refs:
            continue

        params = re.findall(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", stmt_text.lower())
        vals = extract_claimed_values(stmt_text)
        dec_val: Optional[Decimal] = None
        unit: Optional[str] = None
        raw_val: Optional[str] = None
        if vals:
            raw_val = vals[0]
            dec_val, unit, _ = parse_decimal_quantity(raw_val)

        claims.append(
            Claim(
                claim_id=f"claim-{idx}",
                text=stmt_text,
                entity=params[0] if params else None,
                pg_version=pg_version,
                attribute=detect_attribute(stmt_text),
                value=dec_val,
                raw_value=raw_val,
                unit=unit,
                modality=detect_modality(stmt_text),
                conditions=_extract_conditions(stmt_text),
                negated=bool(NEGATION_RE.search(stmt_text)),
                comparison_op=detect_comparison_op(stmt_text),
                evidence=refs,
            )
        )

    return claims, uncited_segments


def require_complete_claim_coverage(draft_answer: str, claims: Sequence[Claim], uncited_segments: Sequence[str]) -> Optional[str]:
    """Returns an error message if any substantive text in draft_answer lacks claim coverage."""
    if uncited_segments:
        return f"Uncited or unbound statement(s): {uncited_segments}"
    if draft_answer.strip() and not claims:
        return "Draft answer produced zero verifiable claims."
    return None
