"""
test_context_resolution.py: Multi-turn ConversationContext tests covering explicit overrides,
pronoun follow-up, entity switch, comparison, version correction, reset, and thread isolation.
"""

from evidenceflow.graph.context import ConversationContext, resolve_conversation_context


KNOWN = {"work_mem", "maintenance_work_mem", "shared_buffers"}


def test_full_multiturn_session_contract():
    ctx = ConversationContext(thread_id="t-1")

    # Turn 1: What is work_mem in version 16?
    ctx = resolve_conversation_context(ctx, "What is work_mem in version 16?", KNOWN)
    assert ctx.active_entities == ["work_mem"]
    assert ctx.active_versions == ["16"]
    assert ctx.needs_clarification is False
    assert ctx.original_query == "What is work_mem in version 16?"

    # Turn 2: What about version 14?
    rev_before = ctx.context_revision
    ctx = resolve_conversation_context(ctx, "What about version 14?", KNOWN)
    assert ctx.active_entities == ["work_mem"]
    assert ctx.active_versions == ["14"]
    assert ctx.context_revision > rev_before
    assert "work_mem" in ctx.resolved_query and "14" in ctx.resolved_query
    assert ctx.original_query == "What about version 14?"

    # Turn 3: Does it apply to every operation?
    ctx = resolve_conversation_context(ctx, "Does it apply to every operation?", KNOWN)
    assert ctx.active_entities == ["work_mem"]
    assert ctx.active_versions == ["14"]
    assert "work_mem" in ctx.resolved_query
    assert ctx.needs_clarification is False

    # Turn 4: Now explain maintenance_work_mem.
    ctx = resolve_conversation_context(ctx, "Now explain maintenance_work_mem.", KNOWN)
    assert ctx.active_entities[0] == "maintenance_work_mem"
    assert "work_mem" in ctx.active_entities

    # Turn 5: Compare their defaults.
    ctx = resolve_conversation_context(ctx, "Compare their defaults.", KNOWN)
    assert ctx.needs_clarification is False
    assert "maintenance_work_mem" in ctx.resolved_query and "work_mem" in ctx.resolved_query

    # Turn 6: Actually, use version 15.
    rev_before_corr = ctx.context_revision
    ctx = resolve_conversation_context(ctx, "Actually, use version 15.", KNOWN)
    assert ctx.active_versions == ["15"]
    assert ctx.context_revision > rev_before_corr

    # Turn 7: Forget earlier settings.
    ctx = resolve_conversation_context(ctx, "Forget earlier settings.", KNOWN)
    assert ctx.active_entities == []
    assert ctx.active_versions == []
    assert ctx.resolved_intent == "reset"


def test_ambiguous_followup_without_prior_entity_requests_clarification():
    ctx = ConversationContext(thread_id="t-empty")
    ctx = resolve_conversation_context(ctx, "Does it require a restart?", KNOWN)
    assert ctx.needs_clarification is True
    ctx_cmp = resolve_conversation_context(
        ConversationContext(thread_id="t-one", active_entities=["work_mem"]),
        "Compare their defaults.",
        KNOWN,
    )
    assert ctx_cmp.needs_clarification is True


def test_default_intent_carries_across_version_and_elliptic_entity_switches():
    ctx = ConversationContext(thread_id="t-intent")
    ctx = resolve_conversation_context(ctx, "What is the default value of work_mem in PostgreSQL 16?", KNOWN)
    assert "default" in (ctx.primary_intent or "")

    # Intervening restart question must not erase primary default intent for subsequent version switch
    ctx = resolve_conversation_context(ctx, "Does it require a server restart?", KNOWN)
    ctx = resolve_conversation_context(ctx, "And in PostgreSQL 14?", KNOWN)
    assert "default value" in ctx.resolved_query
    assert "work_mem" in ctx.resolved_query and "14" in ctx.resolved_query

    # Elliptic entity switch carries default intent
    ctx = resolve_conversation_context(ctx, "What about shared_buffers?", KNOWN)
    assert "default value" in ctx.resolved_query
    assert "shared_buffers" in ctx.resolved_query and "14" in ctx.resolved_query

    # Explicit non-default explanation resets primary_intent and does not inject default
    ctx = resolve_conversation_context(ctx, "Now explain maintenance_work_mem.", KNOWN)
    assert "default value" not in ctx.resolved_query


def test_can_it_be_changed_resolves_while_dummy_subject_does_not():
    from evidenceflow.memory.graph_client import is_follow_up_query

    assert is_follow_up_query("Can it be changed without restart?") is True
    assert is_follow_up_query("Can it be that defaults differ?") is False

    ctx = ConversationContext(thread_id="t-can-it")
    ctx = resolve_conversation_context(ctx, "What does shared_buffers default to in PostgreSQL 16?", KNOWN)
    ctx = resolve_conversation_context(ctx, "Can it be changed without restart?", KNOWN)
    assert ctx.needs_clarification is False
    assert "shared_buffers" in ctx.resolved_query and "16" in ctx.resolved_query


