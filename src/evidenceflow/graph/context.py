"""
context.py: Explicit multi-turn ConversationContext contract and deterministic
entity/version resolution, correction, and reset handling.
"""

import re
from typing import Optional, Sequence, Set
from pydantic import BaseModel, Field

from evidenceflow.memory.graph_client import (
    extract_explicit_version,
    is_follow_up_query,
)
from evidenceflow.verification.typed_facts import detect_attribute

SUPPORTED_VERSIONS: Set[str] = {"14", "15", "16"}
RESET_CONTEXT_RE = re.compile(
    r"\b(?:forget\s+(?:earlier|previous|prior)\s+(?:settings?|context|topics?)|reset\s+context|start\s+over|new\s+topic)\b",
    re.IGNORECASE,
)
VERSION_CORRECTION_RE = re.compile(
    r"\b(?:actually|instead|correction|use|switch\s+to)\b[^.\n]{0,30}\b(?:postgres(?:ql)?|pg|version|v)?\s*(14|15|16)\b",
    re.IGNORECASE,
)
COMPARE_PRIOR_RE = re.compile(
    r"\b(?:compare\s+(?:their|both|those|these)|both\s+(?:settings?|parameters?))\b",
    re.IGNORECASE,
)
ELLIPTIC_SWITCH_RE = re.compile(
    r"^\s*(?:what\s+about|how\s+about|and(?:\s+what\s+about)?)\b",
    re.IGNORECASE,
)


class ConversationContext(BaseModel):
    """
    Explicit multi-turn state contract.
    Memory is untrusted context for query resolution only, never factual evidence.
    """

    thread_id: str
    principal_id: Optional[str] = None
    active_entities: list[str] = Field(default_factory=list)
    active_versions: list[str] = Field(default_factory=list)
    resolved_intent: Optional[str] = None
    primary_intent: Optional[str] = None
    context_revision: int = 0
    evidence_ids: list[str] = Field(default_factory=list)
    needs_clarification: bool = False
    original_query: str = ""
    resolved_query: str = ""


def _extract_named_settings(query: str, known_settings: Set[str]) -> list[str]:
    q_low = query.lower()
    found: list[str] = []
    for setting in sorted(known_settings, key=len, reverse=True):
        if re.search(rf"\b{re.escape(setting.lower())}\b", q_low):
            if not any(setting.lower() in existing for existing in found):
                found.append(setting.lower())
    # Also recognize explicit snake_case parameter tokens not in override set
    for token in re.findall(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", q_low):
        if token not in found and not any(token in existing for existing in found):
            if known_settings:
                if token in known_settings:
                    found.append(token)
            else:
                found.append(token)
    return found


def resolve_conversation_context(
    ctx: ConversationContext,
    query: str,
    known_settings: Optional[Set[str]] = None,
) -> ConversationContext:
    """
    Resolves current turn against ConversationContext:
      - Explicit reset clears active entities/versions/evidence and bumps context_revision.
      - Explicit current-turn settings and version corrections override prior state.
      - Keeps original_query and resolved_query separate for auditability.
      - Flags needs_clarification when follow-up references multiple/missing entities ambiguously.
    """
    settings_vocab = {s.lower() for s in (known_settings or set())}
    cleaned = query.strip()

    if RESET_CONTEXT_RE.search(cleaned):
        return ConversationContext(
            thread_id=ctx.thread_id,
            principal_id=ctx.principal_id,
            active_entities=[],
            active_versions=[],
            resolved_intent="reset",
            primary_intent=None,
            context_revision=ctx.context_revision + 1,
            evidence_ids=[],
            needs_clarification=False,
            original_query=cleaned,
            resolved_query=cleaned,
        )

    explicit_entities = _extract_named_settings(cleaned, settings_vocab)
    explicit_ver = extract_explicit_version(cleaned)
    corr_match = VERSION_CORRECTION_RE.search(cleaned)
    if corr_match:
        explicit_ver = corr_match.group(1)

    new_revision = ctx.context_revision
    new_versions = list(ctx.active_versions)
    if explicit_ver:
        if new_versions != [explicit_ver]:
            new_revision += 1
        new_versions = [explicit_ver]

    attr = detect_attribute(cleaned)
    new_entities = list(ctx.active_entities)
    resolved_query = cleaned
    needs_clarification = False

    carried_default = (ctx.primary_intent == "default") or (ctx.resolved_intent == "default")

    if explicit_entities:
        # Preserve up to 2 recent distinct entities for follow-up comparison ("Compare their defaults")
        merged = list(explicit_entities)
        for prior_e in ctx.active_entities:
            if prior_e not in merged:
                merged.append(prior_e)
        new_entities = merged[:2]
        if attr is None and carried_default and ELLIPTIC_SWITCH_RE.search(cleaned):
            ver_clause = f" in PostgreSQL {new_versions[0]}" if len(new_versions) == 1 else ""
            resolved_query = f"Regarding the default value of {explicit_entities[0]}{ver_clause}: {cleaned}"
        elif new_versions and explicit_ver is None and len(new_versions) == 1:
            resolved_query = f"{cleaned} (PostgreSQL {new_versions[0]})"
        if explicit_entities != ctx.active_entities:
            new_revision += 1
    elif COMPARE_PRIOR_RE.search(cleaned):
        if len(ctx.active_entities) >= 2:
            e1, e2 = ctx.active_entities[0], ctx.active_entities[1]
            ver_clause = f" in PostgreSQL {new_versions[0]}" if len(new_versions) == 1 else ""
            resolved_query = f"Compare {e1} and {e2}{ver_clause}: {cleaned}"
        else:
            needs_clarification = True
    elif explicit_ver and ctx.active_entities and (
        corr_match or is_follow_up_query(cleaned) or len(cleaned.split()) <= 8
    ):
        target_entity = ctx.active_entities[0]
        if attr is None and carried_default:
            resolved_query = f"Regarding the default value of {target_entity} in PostgreSQL {explicit_ver}: {cleaned}"
        else:
            resolved_query = f"Regarding {target_entity} in PostgreSQL {explicit_ver}: {cleaned}"
    elif is_follow_up_query(cleaned):
        if len(ctx.active_entities) == 1:
            target_entity = ctx.active_entities[0]
            ver_clause = f" in PostgreSQL {new_versions[0]}" if len(new_versions) == 1 else ""
            resolved_query = f"Regarding {target_entity}{ver_clause}: {cleaned}"
        else:
            needs_clarification = True

    next_primary = ctx.primary_intent
    if attr == "default" or (explicit_entities and attr is not None):
        next_primary = attr
    elif explicit_entities and attr is None and not ELLIPTIC_SWITCH_RE.search(cleaned):
        next_primary = None

    return ConversationContext(
        thread_id=ctx.thread_id,
        principal_id=ctx.principal_id,
        active_entities=new_entities,
        active_versions=new_versions,
        resolved_intent=attr or ctx.resolved_intent,
        primary_intent=next_primary,
        context_revision=new_revision,
        evidence_ids=list(ctx.evidence_ids) if new_revision == ctx.context_revision else [],
        needs_clarification=needs_clarification,
        original_query=cleaned,
        resolved_query=resolved_query,
    )
