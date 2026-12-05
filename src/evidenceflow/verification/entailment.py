"""
entailment.py: Batched, calibrated L2 semantic entailment interface and fail-closed decisioning.
Evaluates each Claim strictly against its own cited EvidenceRef passages (never uncited context).
"""

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import logging
import math
from typing import Any, Dict, List, Literal, Optional, Protocol, Sequence, Tuple
from pydantic import BaseModel, Field

from evidenceflow.verification.contracts import Claim
from evidenceflow.verification.typed_facts import check_typed_facts

logger = logging.getLogger(__name__)

EntailmentLabel = Literal["entailment", "neutral", "contradiction", "error"]


class EntailmentResult(BaseModel):
    """Per-claim L2 entailment judgment with calibration metadata."""

    claim_id: str
    label: EntailmentLabel
    score: float = Field(ge=0.0, le=1.0)
    evidence_ids: List[str] = Field(default_factory=list)
    model_revision: str = "deterministic-l2-v1"
    threshold_used: float = 0.75
    rationale: str = ""
    error: Optional[str] = None


class EntailmentDecision(BaseModel):
    """Aggregate fail-closed L2 verdict across all claims in a draft response."""

    accepted: bool
    code: str
    reason: str
    results: List[EntailmentResult] = Field(default_factory=list)
    failed_claim_ids: List[str] = Field(default_factory=list)


class EntailmentProvider(Protocol):
    """Protocol for local NLI, rule-based, or independent LLM entailment evaluators."""

    model_revision: str

    def evaluate_batch(
        self,
        claims: Sequence[Claim],
        passage_map: Dict[str, Dict[str, Any]],
        threshold: float = 0.75,
    ) -> List[EntailmentResult]:
        ...


class RuleBasedEntailmentProvider:
    """
    Deterministic, zero-API L2 entailment provider evaluating each Claim strictly
    against its own cited EvidenceRef passages via typed fact and polarity checks.
    """

    model_revision: str = "deterministic-typed-l2-v1"

    def evaluate_batch(
        self,
        claims: Sequence[Claim],
        passage_map: Dict[str, Dict[str, Any]],
        threshold: float = 0.75,
    ) -> List[EntailmentResult]:
        results: List[EntailmentResult] = []
        for claim in claims:
            cited_ids = [ref.chunk_id for ref in claim.evidence]
            cited_passages = [passage_map[cid] for cid in cited_ids if cid in passage_map]
            typed_res = check_typed_facts(claim, cited_passages)
            if not typed_res.passed:
                contradiction_codes = {
                    "VALUE_MISMATCH",
                    "SENTINEL_MISMATCH",
                    "ATTRIBUTE_MISMATCH",
                    "NEGATION_CONTRADICTION",
                    "COMPARISON_INVERSION",
                    "MODALITY_MISMATCH",
                    "WRONG_SUBJECT",
                    "VERSION_MISMATCH",
                }
                label: EntailmentLabel = (
                    "contradiction" if typed_res.code in contradiction_codes else "neutral"
                )
                score = 0.15 if label == "contradiction" else 0.45
                results.append(
                    EntailmentResult(
                        claim_id=claim.claim_id,
                        label=label,
                        score=score,
                        evidence_ids=cited_ids,
                        model_revision=self.model_revision,
                        threshold_used=threshold,
                        rationale=typed_res.reason or f"Failed typed check: {typed_res.code}",
                    )
                )
                continue

            results.append(
                EntailmentResult(
                    claim_id=claim.claim_id,
                    label="entailment",
                    score=0.95,
                    evidence_ids=cited_ids,
                    model_revision=self.model_revision,
                    threshold_used=threshold,
                    rationale="Typed contract, polarity, modality, and cited evidence spans entailed.",
                )
            )
        return results


def decide_fail_closed(
    claims: Sequence[Claim],
    results: Sequence[EntailmentResult],
    threshold: float = 0.75,
) -> EntailmentDecision:
    """
    Fail-closed decision across claim entailment results.
    Any missing, malformed, error, neutral, contradiction, or sub-threshold result rejects.
    """
    if not claims:
        return EntailmentDecision(
            accepted=False,
            code="NO_CLAIMS",
            reason="No verifiable claims extracted; failing closed.",
            results=list(results),
        )

    by_id: Dict[str, EntailmentResult] = {}
    for res in results:
        by_id[res.claim_id] = res

    failed: List[str] = []
    reasons: List[str] = []
    for claim in claims:
        res = by_id.get(claim.claim_id)
        if res is None:
            failed.append(claim.claim_id)
            reasons.append(f"{claim.claim_id}: missing verifier result")
            continue
        if res.error or res.label == "error":
            failed.append(claim.claim_id)
            reasons.append(f"{claim.claim_id}: verifier error ({res.error or res.rationale})")
            continue
        if math.isnan(res.score) or math.isinf(res.score):
            failed.append(claim.claim_id)
            reasons.append(f"{claim.claim_id}: malformed score")
            continue
        if res.label != "entailment" or res.score < threshold:
            failed.append(claim.claim_id)
            reasons.append(
                f"{claim.claim_id}: label={res.label} score={res.score:.2f} < {threshold:.2f} ({res.rationale})"
            )

    if failed:
        return EntailmentDecision(
            accepted=False,
            code="L2_REJECTED",
            reason="; ".join(reasons),
            results=list(results),
            failed_claim_ids=failed,
        )

    return EntailmentDecision(
        accepted=True,
        code="L2_AFFIRMED",
        reason=f"All {len(claims)} claim(s) entailed above threshold {threshold:.2f}.",
        results=list(results),
        failed_claim_ids=[],
    )


def evaluate_entailment_batch(
    claims: Sequence[Claim],
    passages: Sequence[Dict[str, Any]],
    provider: Optional[EntailmentProvider] = None,
    threshold: float = 0.75,
    deadline_s: float = 5.0,
) -> EntailmentDecision:
    """
    Executes batched L2 entailment with a strict deadline and fail-closed error handling.
    """
    if not claims:
        return decide_fail_closed(claims, [], threshold=threshold)

    prov = provider or RuleBasedEntailmentProvider()
    passage_map = {(p.get("chunk_id") or p.get("id")): p for p in passages if (p.get("chunk_id") or p.get("id"))}

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(prov.evaluate_batch, claims, passage_map, threshold)
            raw_results = fut.result(timeout=deadline_s)
    except FuturesTimeoutError:
        err_results = [
            EntailmentResult(
                claim_id=c.claim_id,
                label="error",
                score=0.0,
                evidence_ids=[e.chunk_id for e in c.evidence],
                model_revision=getattr(prov, "model_revision", "unknown"),
                threshold_used=threshold,
                rationale="Entailment verifier timed out.",
                error="TIMEOUT",
            )
            for c in claims
        ]
        return decide_fail_closed(claims, err_results, threshold=threshold)
    except Exception as exc:
        err_results = [
            EntailmentResult(
                claim_id=c.claim_id,
                label="error",
                score=0.0,
                evidence_ids=[e.chunk_id for e in c.evidence],
                model_revision=getattr(prov, "model_revision", "unknown"),
                threshold_used=threshold,
                rationale=f"Entailment verifier failed: {exc}",
                error="PROVIDER_ERROR",
            )
            for c in claims
        ]
        return decide_fail_closed(claims, err_results, threshold=threshold)

    if not isinstance(raw_results, list):
        return EntailmentDecision(
            accepted=False,
            code="L2_REJECTED",
            reason="Malformed provider response: expected list of EntailmentResult.",
            failed_claim_ids=[c.claim_id for c in claims],
        )

    return decide_fail_closed(claims, raw_results, threshold=threshold)


def calibrate_threshold(
    validation_samples: Sequence[Tuple[float, bool]],
    min_supported_coverage: float = 0.85,
) -> Dict[str, float]:
    """
    Calibrates an entailment acceptance threshold on labeled validation pairs (score, is_supported).
    Minimizes false acceptance rate among thresholds that maintain >= min_supported_coverage.
    """
    if not validation_samples:
        raise ValueError("validation_samples must not be empty")

    total_pos = sum(1 for _, supported in validation_samples if supported)
    total_neg = sum(1 for _, supported in validation_samples if not supported)
    if total_pos == 0:
        raise ValueError("validation_samples must include at least one supported claim")

    candidates = sorted({round(0.50 + 0.05 * i, 2) for i in range(10)} | {round(s, 4) for s, _ in validation_samples})
    best: Optional[Dict[str, float]] = None

    for t in candidates:
        tp = sum(1 for s, sup in validation_samples if sup and s >= t)
        fp = sum(1 for s, sup in validation_samples if (not sup) and s >= t)
        coverage = tp / total_pos
        false_accept = (fp / total_neg) if total_neg > 0 else 0.0
        if coverage + 1e-12 >= min_supported_coverage:
            if (
                best is None
                or false_accept < best["false_acceptance_rate"]
                or (
                    false_accept == best["false_acceptance_rate"]
                    and (
                        coverage > best["supported_coverage"]
                        or (coverage == best["supported_coverage"] and t > best["threshold"])
                    )
                )
            ):
                best = {
                    "threshold": float(t),
                    "false_acceptance_rate": float(false_accept),
                    "supported_coverage": float(coverage),
                }

    if best is None:
        # Fall back to lowest threshold if no candidate meets min_supported_coverage
        t = candidates[0]
        tp = sum(1 for s, sup in validation_samples if sup and s >= t)
        fp = sum(1 for s, sup in validation_samples if (not sup) and s >= t)
        return {
            "threshold": float(t),
            "false_acceptance_rate": float((fp / total_neg) if total_neg > 0 else 0.0),
            "supported_coverage": float(tp / total_pos),
        }

    return best
