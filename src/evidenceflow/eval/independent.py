"""
independent.py: Independent claim-level evaluation schema and scoring metrics
(decision accuracy, answerable coverage, unexpected-answer rate, required claim recall,
qualifier preservation, forbidden claim check, and Wilson confidence intervals).
"""

import math
import re
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
from pydantic import BaseModel, Field

from evidenceflow.eval.metrics import check_value_accuracy


class RequiredClaimSpec(BaseModel):
    entity: str
    attribute: str
    value: Optional[str] = None
    unit: Optional[str] = None
    modality: Optional[str] = None
    required_qualifier: Optional[str] = None


class GoldEvidenceSpec(BaseModel):
    chunk_id: str
    quote: str


class IndependentEvalCase(BaseModel):
    id: str
    category: str
    question: str
    version_scope: List[str]
    expected_decision: Literal["answer", "abstain"]
    required_claims: List[RequiredClaimSpec] = Field(default_factory=list)
    forbidden_claims: List[str] = Field(default_factory=list)
    gold_evidence: List[GoldEvidenceSpec] = Field(default_factory=list)
    group_id: str
    review_status: Literal["pending", "reviewed"] = "pending"


class CaseEvalOutcome(BaseModel):
    case_id: str
    category: str
    group_id: str
    expected_decision: Literal["answer", "abstain"]
    observed_decision: Literal["answer", "abstain"]
    decision_correct: bool
    required_claims_matched: int = 0
    required_claims_total: int = 0
    qualifiers_preserved: int = 0
    qualifiers_total: int = 0
    forbidden_violations: int = 0
    error_category: Optional[str] = None


def wilson_interval(successes: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    """Computes Wilson score interval (lower, upper) in [0.0, 1.0]."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (max(0.0, round(center - half, 4)), min(1.0, round(center + half, 4)))


def evaluate_independent_case(
    case: IndependentEvalCase,
    answer_text: str,
    is_abstained: bool,
) -> CaseEvalOutcome:
    """Independently grades decision, required claims/values, qualifiers, and forbidden claims."""
    observed: Literal["answer", "abstain"] = "abstain" if is_abstained else "answer"
    decision_correct = observed == case.expected_decision

    err_cat: Optional[str] = None
    if not decision_correct:
        err_cat = "unexpected_answer" if case.expected_decision == "abstain" else "false_refusal"

    req_matched = 0
    qual_matched = 0
    qual_total = 0
    forbidden_hits = 0

    if case.expected_decision == "answer" and not is_abstained:
        ans_low = answer_text.lower()
        for rc in case.required_claims:
            val_ok = True
            if rc.value is not None:
                expected_val = f"{rc.value}{rc.unit or ''}"
                val_ok = check_value_accuracy(answer_text, expected_val)
            entity_ok = rc.entity.lower() in ans_low
            if val_ok and entity_ok:
                req_matched += 1
            if rc.required_qualifier:
                qual_total += 1
                if re.search(re.escape(rc.required_qualifier), ans_low, re.IGNORECASE):
                    qual_matched += 1

        for fc in case.forbidden_claims:
            if fc.lower() in ans_low:
                forbidden_hits += 1

        if err_cat is None:
            if forbidden_hits > 0:
                err_cat = "forbidden_claim"
            elif req_matched < len(case.required_claims):
                err_cat = "missing_required_claim"
            elif qual_matched < qual_total:
                err_cat = "missing_qualifier"
    elif case.expected_decision == "answer" and is_abstained:
        qual_total = sum(1 for rc in case.required_claims if rc.required_qualifier)

    return CaseEvalOutcome(
        case_id=case.id,
        category=case.category,
        group_id=case.group_id,
        expected_decision=case.expected_decision,
        observed_decision=observed,
        decision_correct=decision_correct,
        required_claims_matched=req_matched,
        required_claims_total=len(case.required_claims),
        qualifiers_preserved=qual_matched,
        qualifiers_total=qual_total,
        forbidden_violations=forbidden_hits,
        error_category=err_cat,
    )


def aggregate_independent_outcomes(outcomes: Sequence[CaseEvalOutcome]) -> Dict[str, Any]:
    """Aggregates confusion counts, coverage, claim recall, qualifier rate, and 95% CIs."""
    total = len(outcomes)
    ans_cases = [o for o in outcomes if o.expected_decision == "answer"]
    ref_cases = [o for o in outcomes if o.expected_decision == "abstain"]

    dec_correct = sum(1 for o in outcomes if o.decision_correct)
    ans_covered = sum(1 for o in ans_cases if o.observed_decision == "answer")
    unexpected_ans = sum(1 for o in ref_cases if o.observed_decision == "answer")

    req_tot = sum(o.required_claims_total for o in ans_cases)
    req_hit = sum(o.required_claims_matched for o in ans_cases)
    qual_tot = sum(o.qualifiers_total for o in ans_cases)
    qual_hit = sum(o.qualifiers_preserved for o in ans_cases)
    forbidden_total = sum(o.forbidden_violations for o in outcomes)

    by_category: Dict[str, Dict[str, int]] = {}
    for o in outcomes:
        cat = by_category.setdefault(o.category, {"total": 0, "correct": 0})
        cat["total"] += 1
        if o.decision_correct and o.error_category is None:
            cat["correct"] += 1

    return {
        "total_cases": total,
        "decision_accuracy": (dec_correct / total) if total else 0.0,
        "decision_accuracy_ci95": wilson_interval(dec_correct, total),
        "answerable_coverage": (ans_covered / len(ans_cases)) if ans_cases else 0.0,
        "unexpected_answer_rate": (unexpected_ans / len(ref_cases)) if ref_cases else 0.0,
        "required_claim_recall": (req_hit / req_tot) if req_tot else 1.0,
        "qualifier_preservation": (qual_hit / qual_tot) if qual_tot else 1.0,
        "forbidden_claim_violations": forbidden_total,
        "by_category": by_category,
    }
