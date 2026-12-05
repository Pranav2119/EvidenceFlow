"""
contracts.py: Pydantic v2 typed contracts for source-bound claims and evidence spans.
"""

from decimal import Decimal
from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator

PgVersion = Literal["14", "15", "16"]
ClaimAttribute = Literal["default", "min", "max", "enum", "behavior", "range"]
ClaimModality = Literal["typical", "fixed", "conditional", "sentinel", "unspecified"]
ComparisonOp = Literal["eq", "lt", "lte", "gt", "gte"]


class EvidenceRef(BaseModel):
    """Exact character-span reference into a versioned documentation chunk."""

    chunk_id: str = Field(min_length=1)
    pg_version: PgVersion
    content_hash: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_span_bounds(self) -> "EvidenceRef":
        if self.end <= self.start:
            raise ValueError(f"EvidenceRef end ({self.end}) must be > start ({self.start})")
        return self

    def resolve_span(self, passage_text: str) -> str:
        """Validates span bounds against passage_text and returns the cited substring."""
        if self.end > len(passage_text):
            raise ValueError(
                f"EvidenceRef span [{self.start}:{self.end}] exceeds passage length ({len(passage_text)})"
            )
        return passage_text[self.start : self.end]


class Claim(BaseModel):
    """Structured atomic claim extracted from or bound to a draft response."""

    claim_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    entity: Optional[str] = None
    pg_version: PgVersion
    attribute: Optional[ClaimAttribute] = None
    value: Optional[Decimal] = None
    raw_value: Optional[str] = None
    unit: Optional[str] = None
    modality: ClaimModality = "unspecified"
    conditions: list[str] = Field(default_factory=list)
    negated: bool = False
    comparison_op: Optional[ComparisonOp] = None
    evidence: list[EvidenceRef] = Field(min_length=1)


class TypedFactRecord(BaseModel):
    """Reviewed or extracted parameter fact anchored to an exact documentation span."""

    corpus_revision: str = Field(min_length=1)
    pg_version: PgVersion
    parameter_name: str = Field(min_length=1)
    attribute_type: ClaimAttribute
    raw_value: str = Field(min_length=1)
    normalized_value: Optional[Decimal] = None
    unit: Optional[str] = None
    modality: ClaimModality = "fixed"
    condition_text: Optional[str] = None
    source_chunk_id: str = Field(min_length=1)
    source_hash: str = Field(min_length=1)
    span_start: int = Field(ge=0)
    span_end: int = Field(gt=0)
    review_status: Literal["pending", "approved", "rejected"] = "pending"

    @model_validator(mode="after")
    def validate_span(self) -> "TypedFactRecord":
        if self.span_end <= self.span_start:
            raise ValueError("span_end must be greater than span_start")
        return self


class ClaimVerificationResult(BaseModel):
    """Structured result for deterministic and semantic claim verification."""

    claim_id: str
    passed: bool
    code: Optional[str] = None
    reason: Optional[str] = None
    checks: dict[str, bool] = Field(default_factory=dict)
