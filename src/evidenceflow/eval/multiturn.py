"""
multiturn.py: Session-level multi-turn evaluation and A-E ablation configuration descriptors.
"""

from typing import Any, Callable, Dict, List, Optional, Sequence, Set
from pydantic import BaseModel, Field

from evidenceflow.graph.context import ConversationContext, resolve_conversation_context


class TurnExpectation(BaseModel):
    query: str
    expected_entities: List[str] = Field(default_factory=list)
    expected_versions: List[str] = Field(default_factory=list)
    expect_clarification: bool = False
    expect_reset: bool = False


class SessionFixture(BaseModel):
    session_id: str
    turns: List[TurnExpectation]


ABLATION_MATRIX: List[Dict[str, Any]] = [
    {"id": "A", "name": "Stateless", "context": False, "checkpoint": False, "neo4j": False, "cache": False},
    {"id": "B", "name": "In-Process Context", "context": True, "checkpoint": False, "neo4j": False, "cache": False},
    {"id": "C", "name": "Checkpointed Context", "context": True, "checkpoint": True, "neo4j": False, "cache": False},
    {"id": "D", "name": "Context + Neo4j Graph", "context": True, "checkpoint": True, "neo4j": True, "cache": False},
    {"id": "E", "name": "Full + Validated Cache", "context": True, "checkpoint": True, "neo4j": True, "cache": True},
]


def evaluate_multiturn_sessions(
    sessions: Sequence[SessionFixture],
    known_settings: Set[str],
    resolver: Callable[[ConversationContext, str, Optional[Set[str]]], ConversationContext] = resolve_conversation_context,
) -> Dict[str, Any]:
    """Evaluates turn-level and full-session context resolution accuracy without cross-thread leakage."""
    total_turns = 0
    matched_turns = 0
    full_sessions_passed = 0
    cross_thread_leaks = 0

    for session in sessions:
        ctx = ConversationContext(thread_id=session.session_id)
        session_ok = True
        for turn in session.turns:
            total_turns += 1
            ctx = resolver(ctx, turn.query, known_settings)
            if ctx.thread_id != session.session_id:
                cross_thread_leaks += 1
                session_ok = False

            entities_ok = all(e in ctx.active_entities for e in turn.expected_entities)
            if turn.expect_reset:
                entities_ok = ctx.active_entities == [] and ctx.active_versions == []
            versions_ok = (ctx.active_versions == turn.expected_versions) if turn.expected_versions else True
            clar_ok = ctx.needs_clarification == turn.expect_clarification

            if entities_ok and versions_ok and clar_ok:
                matched_turns += 1
            else:
                session_ok = False

        if session_ok:
            full_sessions_passed += 1

    return {
        "total_sessions": len(sessions),
        "full_sessions_passed": full_sessions_passed,
        "full_session_accuracy": (full_sessions_passed / len(sessions)) if sessions else 0.0,
        "total_turns": total_turns,
        "turn_resolution_accuracy": (matched_turns / total_turns) if total_turns else 0.0,
        "cross_thread_leaks": cross_thread_leaks,
    }
