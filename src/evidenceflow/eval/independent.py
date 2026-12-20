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
    review_status: Literal["pending", "corpus_verified", "reviewed"] = "pending"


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


def verify_dataset_provenance(
    cases: Sequence[IndependentEvalCase],
    chunks_by_id: Dict[str, Dict[str, Any]],
) -> List[str]:
    """Verifies that every gold_evidence chunk_id and quote exists verbatim in chunks_by_id."""
    errors: List[str] = []
    for case in cases:
        for ev in case.gold_evidence:
            chunk = chunks_by_id.get(ev.chunk_id)
            if not chunk:
                errors.append(f"{case.id}: missing gold chunk '{ev.chunk_id}'")
                continue
            if ev.quote not in chunk.get("content", ""):
                errors.append(f"{case.id}: quote not found verbatim in '{ev.chunk_id}'")
    return errors


def run_independent_suite(
    dataset_path: str = "data/benchmarks/benchmark_independent_100.json",
    gemini_enabled: bool = False,
    enable_structured_fast_path: bool = False,
    delay_seconds: float = 0.0,
    limit: Optional[int] = None,
    repeats: int = 1,
    skip_warmup: bool = True,
    stop_on_quota: bool = False,
) -> Dict[str, Any]:
    """Executes an IndependentEvalCase dataset through run_pipeline and aggregates metrics."""
    import json
    from pathlib import Path
    import time
    from evidenceflow.config import get_settings
    from evidenceflow.eval.metrics import get_dataset_metadata
    from evidenceflow.graph.workflow import run_pipeline
    from evidenceflow.observability.metrics import compute_quantiles

    raw = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    meta = get_dataset_metadata(raw)
    cases = [IndependentEvalCase(**c) for c in raw["cases"]]
    if limit is not None:
        cases = cases[:limit]

    settings = get_settings()
    orig_key = settings.GEMINI_API_KEY
    orig_fp = settings.ENABLE_STRUCTURED_FAST_PATH
    outcomes: List[CaseEvalOutcome] = []
    latencies: List[float] = []
    case_records: List[Dict[str, Any]] = []

    try:
        if not gemini_enabled:
            settings.GEMINI_API_KEY = ""
        settings.ENABLE_STRUCTURED_FAST_PATH = enable_structured_fast_path

        quota_exhausted = False
        unreliable_from_case: Optional[str] = None
        total_gemini_logical_calls_used = 0
        total_gemini_attempts_used = 0
        for idx, case in enumerate(cases, start=1):
            # Do not pass explicit version hint for version_missing cases so pipeline resolves default scope.
            ver = case.version_scope[-1] if (len(case.version_scope) == 1 and case.category != "version_missing") else None
            if not skip_warmup:
                _ = run_pipeline(
                    query=case.question,
                    version=ver,
                    thread_id=f"ind-{case.id}-warmup",
                    use_postgres_checkpointer=False,
                    enable_memory=False,
                    enable_cache=False,
                    enable_structured_fast_path=enable_structured_fast_path,
                )

            case_lats: List[float] = []
            case_gemini_logical_calls = 0
            case_gemini_attempts = 0
            case_used_fallback = False
            case_fallback_nodes: List[str] = []
            case_synth_mode: Optional[str] = None
            case_prompt_tokens = 0
            case_candidate_tokens = 0
            case_thinking_tokens = 0
            case_total_tokens = 0
            state = None
            for rep in range(max(1, repeats)):
                t0 = time.perf_counter()
                state = run_pipeline(
                    query=case.question,
                    version=ver,
                    thread_id=f"ind-{case.id}-r{rep}",
                    use_postgres_checkpointer=False,
                    enable_memory=False,
                    enable_cache=False,
                    enable_structured_fast_path=enable_structured_fast_path,
                )
                dur_ms = (time.perf_counter() - t0) * 1000.0
                latencies.append(dur_ms)
                case_lats.append(dur_ms)

                audit = list(getattr(state, "audit_trail", []) or [])
                rep_logical_calls = sum(
                    1
                    for s in audit
                    if isinstance(s, dict) and s.get("usage_source") in {"provider", "unknown"}
                )
                rep_attempts = sum(
                    max(1, int(s.get("gemini_attempts") or (1 + int(s.get("retry_count") or 0))))
                    for s in audit
                    if isinstance(s, dict) and s.get("usage_source") in {"provider", "unknown"}
                )
                case_gemini_logical_calls += rep_logical_calls
                case_gemini_attempts += rep_attempts
                total_gemini_logical_calls_used += rep_logical_calls
                total_gemini_attempts_used += rep_attempts

                for s in audit:
                    if not isinstance(s, dict):
                        continue
                    if s.get("usage_source") == "provider":
                        case_prompt_tokens += int(s.get("prompt_tokens") or 0)
                        case_candidate_tokens += int(s.get("candidate_tokens") or 0)
                        case_thinking_tokens += int(s.get("thinking_tokens") or 0)
                        case_total_tokens += int(s.get("total_tokens") or 0)

                aw_entries = [s for s in audit if isinstance(s, dict) and s.get("node") == "answer_writer"]
                aw_entry = aw_entries[-1] if aw_entries else {}
                if aw_entry:
                    case_synth_mode = aw_entry.get("synthesis_mode")

                rep_fallback_nodes = [
                    str(s.get("node") or "unknown")
                    for s in audit
                    if isinstance(s, dict)
                    and (
                        (s.get("node") == "answer_writer" and s.get("action") == "answer_drafted" and s.get("synthesis_mode") == "fallback")
                        or s.get("llm_status") in {"error", "circuit_open"}
                    )
                ]
                if rep_fallback_nodes:
                    case_used_fallback = True
                    for n in rep_fallback_nodes:
                        if n not in case_fallback_nodes:
                            case_fallback_nodes.append(n)

                if gemini_enabled:
                    llm_err = any(
                        isinstance(s, dict) and s.get("node") == "answer_writer" and s.get("llm_status") in {"error", "circuit_open"}
                        for s in audit
                    )
                    if llm_err and not quota_exhausted:
                        quota_exhausted = True
                        unreliable_from_case = case.id

            assert state is not None
            dur_ms = case_lats[-1]
            if quota_exhausted and stop_on_quota:
                case_records.append({
                    "id": case.id,
                    "category": case.category,
                    "group_id": case.group_id,
                    "expected_decision": case.expected_decision,
                    "observed_decision": "unreliable_quota",
                    "decision_correct": False,
                    "unreliable": True,
                    "target_version": getattr(state, "target_version", None),
                    "abstention_code": getattr(state, "abstention_code", None),
                    "latency_ms": round(dur_ms, 2),
                })
                break

            retrieved_ids = [
                str(p.get("chunk_id") or p.get("id") or "")
                for p in (state.retrieved_passages or [])
                if (p.get("chunk_id") or p.get("id"))
            ]
            gold_ids = {ev.chunk_id for ev in case.gold_evidence}
            gold_in_top1: Optional[bool] = None
            gold_in_top5: Optional[bool] = None
            rr: Optional[float] = None
            if gold_ids:
                top5 = retrieved_ids[:5]
                gold_in_top1 = bool(retrieved_ids and retrieved_ids[0] in gold_ids)
                gold_in_top5 = any(cid in gold_ids for cid in top5)
                rr = 0.0
                for rank, cid in enumerate(retrieved_ids, start=1):
                    if cid in gold_ids:
                        rr = round(1.0 / rank, 4)
                        break

            outcome = evaluate_independent_case(case, state.draft_answer, state.is_abstained)
            outcomes.append(outcome)
            case_records.append({
                "id": case.id,
                "category": case.category,
                "group_id": case.group_id,
                "expected_decision": case.expected_decision,
                "observed_decision": outcome.observed_decision,
                "decision_correct": outcome.decision_correct,
                "required_claims_matched": outcome.required_claims_matched,
                "required_claims_total": outcome.required_claims_total,
                "target_version": getattr(state, "target_version", None),
                "abstention_code": getattr(state, "abstention_code", None),
                "route_source": getattr(state, "route_source", None),
                "latency_ms": round(dur_ms, 2),
                "error_category": outcome.error_category,
                "synthesis_mode": case_synth_mode,
                "used_fallback": case_used_fallback,
                "fallback_nodes": case_fallback_nodes,
                "gemini_calls_used": case_gemini_logical_calls,
                "gemini_logical_calls_used": case_gemini_logical_calls,
                "gemini_attempts_used": case_gemini_attempts,
                "prompt_tokens": case_prompt_tokens,
                "candidate_tokens": case_candidate_tokens,
                "thinking_tokens": case_thinking_tokens,
                "total_tokens": case_total_tokens,
                "gold_chunk_ids": sorted(gold_ids),
                "gold_in_top1": gold_in_top1,
                "gold_in_top5": gold_in_top5,
                "reciprocal_rank": rr,
                "retrieved_chunk_ids": retrieved_ids,
                "unreliable": quota_exhausted,
                "draft_answer": state.draft_answer,
            })

            if gemini_enabled and delay_seconds > 0:
                audit = getattr(state, "audit_trail", [])
                llm_calls = (1 if any(s.get("synthesis_mode") == "llm" for s in audit) else 0) + (
                    1 if getattr(state, "l2_invoked", False) else 0
                )
                if llm_calls > 0:
                    time.sleep(delay_seconds * llm_calls)
                    if delay_seconds < 4.0 and idx % 5 == 0:
                        time.sleep(10.0)
    finally:
        settings.GEMINI_API_KEY = orig_key
        settings.ENABLE_STRUCTURED_FAST_PATH = orig_fp

    summary = aggregate_independent_outcomes(outcomes)
    ret_eval = [r for r in case_records if r.get("gold_in_top5") is not None]
    ret_by_cat: Dict[str, Dict[str, Any]] = {}
    for r in ret_eval:
        cat = str(r["category"])
        b = ret_by_cat.setdefault(cat, {"evaluated": 0, "top1_hits": 0, "top5_hits": 0, "rr_sum": 0.0})
        b["evaluated"] += 1
        b["top1_hits"] += int(bool(r["gold_in_top1"]))
        b["top5_hits"] += int(bool(r["gold_in_top5"]))
        b["rr_sum"] += float(r["reciprocal_rank"] or 0.0)
    for cat, b in ret_by_cat.items():
        n = b["evaluated"]
        b["recall_at_1"] = round(b["top1_hits"] / n, 4) if n else 0.0
        b["recall_at_5"] = round(b["top5_hits"] / n, 4) if n else 0.0
        b["mrr"] = round(b["rr_sum"] / n, 4) if n else 0.0
        b.pop("rr_sum", None)

    q = compute_quantiles(latencies, (50.0, 95.0, 99.0))
    fallback_case_ids = [r["id"] for r in case_records if r.get("used_fallback")]
    return {
        "dataset_file": Path(dataset_path).name,
        "dataset_version": meta["dataset_version"],
        "dataset_sha256": meta["dataset_sha256"],
        "gemini_mode": "ON" if gemini_enabled else "OFF",
        "gemini_model": str(getattr(settings, "GEMINI_MODEL", "unknown")),
        "structured_fast_path": enable_structured_fast_path,
        "repeats": repeats,
        "warmup_discarded": not skip_warmup,
        "quota_exhausted": quota_exhausted,
        "unreliable_from_case": unreliable_from_case,
        "metrics": {
            **summary,
            "gemini_model": str(getattr(settings, "GEMINI_MODEL", "unknown")),
            "gemini_calls_used": total_gemini_logical_calls_used,
            "gemini_logical_calls_used": total_gemini_logical_calls_used,
            "gemini_attempts_used": total_gemini_attempts_used,
            "fallback_cases_count": len(fallback_case_ids),
            "fallback_case_ids": fallback_case_ids,
            "retrieval_evaluated_cases": len(ret_eval),
            "retrieval_recall_at_1": round(sum(1 for r in ret_eval if r["gold_in_top1"]) / len(ret_eval), 4) if ret_eval else 0.0,
            "retrieval_recall_at_5": round(sum(1 for r in ret_eval if r["gold_in_top5"]) / len(ret_eval), 4) if ret_eval else 0.0,
            "retrieval_mrr": round(sum(float(r["reciprocal_rank"] or 0.0) for r in ret_eval) / len(ret_eval), 4) if ret_eval else 0.0,
            "by_category_retrieval": ret_by_cat,
            "latency_p50_ms": round(q[50.0], 2),
            "latency_p95_ms": round(q[95.0], 2),
            "latency_p99_ms": round(q[99.0], 2),
        },
        "case_results": case_records,
    }


def export_sme_review_markdown(
    dataset_path: str = "data/benchmarks/benchmark_independent_250.json",
    output_path: str = "docs/sme_review_250.md",
    only_unreviewed: bool = True,
) -> Dict[str, Any]:
    """Exports an IndependentEvalCase dataset to a human SME review worksheet."""
    import json
    from pathlib import Path

    raw = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    cases = [IndependentEvalCase(**c) for c in raw["cases"]]
    selected = [c for c in cases if (not only_unreviewed or c.review_status != "reviewed")]

    lines = [
        f"# Independent Benchmark SME Review Sheet ({Path(dataset_path).name})",
        "",
        f"- **Dataset version:** `{raw.get('version', 'unknown')}`",
        f"- **Total cases:** `{len(cases)}`",
        f"- **Cases needing SME sign-off (`review_status != 'reviewed'`):** `{sum(1 for c in cases if c.review_status != 'reviewed')}`",
        "- **Instructions:** Verify question clarity, `version_scope`, `expected_decision`, `required_claims` + `required_qualifier`, `forbidden_claims`, and verbatim `gold_evidence` against official PostgreSQL docs. Once verified, update `review_status` in JSON to `\"reviewed\"`.",
        "",
    ]

    for c in selected:
        lines.extend([
            f"## `{c.id}` — {c.category} (`{c.review_status}`)",
            f"- **Question:** {c.question}",
            f"- **Version scope:** `{', '.join(c.version_scope)}` | **Expected decision:** `{c.expected_decision}` | **Group:** `{c.group_id}`",
        ])
        if c.required_claims:
            claims_str = "; ".join(
                f"`{rc.entity}.{rc.attribute}={rc.value}{rc.unit or ''}`"
                + (f" (qualifier: `{rc.required_qualifier}`)" if rc.required_qualifier else "")
                for rc in c.required_claims
            )
            lines.append(f"- **Required claims:** {claims_str}")
        if c.forbidden_claims:
            lines.append(f"- **Forbidden claims:** `{', '.join(c.forbidden_claims)}`")
        if c.gold_evidence:
            ev_str = "; ".join(f"`{ev.chunk_id}`: \"{ev.quote}\"" for ev in c.gold_evidence)
            lines.append(f"- **Gold evidence:** {ev_str}")
        lines.extend([
            "- **SME Sign-off:** `[ ] Approved` / `[ ] Needs Revision` — **Reviewer / Notes:**",
            "",
        ])

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return {
        "total_cases": len(cases),
        "exported_cases": len(selected),
        "unreviewed_cases": sum(1 for c in cases if c.review_status != "reviewed"),
        "output_path": str(out),
    }


def main() -> None:
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Run independent evaluation suite.")
    parser.add_argument("--dataset", default="data/benchmarks/benchmark_independent_100.json")
    parser.add_argument("--no-gemini", action="store_true")
    parser.add_argument("--enable-fast-path", action="store_true")
    parser.add_argument("--delay", type=float, default=1.5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--with-warmup", action="store_true", help="Discard one warm-up call per question before timed repeats")
    parser.add_argument("--stop-on-quota", action="store_true", help="Stop immediately if Gemini returns an error/circuit_open status")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--export-review-md", type=str, default=None, help="Write a Markdown SME review worksheet instead of running eval")
    args = parser.parse_args()

    if args.export_review_md:
        info = export_sme_review_markdown(dataset_path=args.dataset, output_path=args.export_review_md)
        print(
            f"Exported SME review worksheet to {info['output_path']} "
            f"({info['exported_cases']}/{info['total_cases']} cases, {info['unreviewed_cases']} unreviewed)"
        )
        return

    res = run_independent_suite(
        dataset_path=args.dataset,
        gemini_enabled=not args.no_gemini,
        enable_structured_fast_path=args.enable_fast_path,
        delay_seconds=args.delay,
        limit=args.limit,
        repeats=args.repeats,
        skip_warmup=not args.with_warmup,
        stop_on_quota=args.stop_on_quota,
    )
    m = res["metrics"]
    print(f"Dataset: {res['dataset_file']} ({m['total_cases']} cases) | Gemini={res['gemini_mode']} | FastPath={res['structured_fast_path']}")
    print(f"Decision Accuracy:      {m['decision_accuracy']*100:.1f}% (CI95: {m['decision_accuracy_ci95']})")
    print(f"Answerable Coverage:    {m['answerable_coverage']*100:.1f}%")
    print(f"Unexpected Answer Rate: {m['unexpected_answer_rate']*100:.1f}%")
    print(f"Required Claim Recall:  {m['required_claim_recall']*100:.1f}%")
    print(f"Qualifier Preservation: {m['qualifier_preservation']*100:.1f}%")
    print(f"Forbidden Violations:   {m['forbidden_claim_violations']}")
    print(f"Gemini Model:           {m['gemini_model']}")
    print(f"Gemini Logical Calls:   {m['gemini_logical_calls_used']} (HTTP attempts incl. retries: {m['gemini_attempts_used']})")
    print(f"Fallback Cases:         {m['fallback_cases_count']} ({m['fallback_case_ids']})")
    print(f"Latency p50/p95/p99:    {m['latency_p50_ms']} / {m['latency_p95_ms']} / {m['latency_p99_ms']} ms")
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved results to: {out}")


if __name__ == "__main__":
    main()
