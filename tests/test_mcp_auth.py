"""
test_mcp_auth.py: Security and tenant-isolation tests for non-local MCP authentication,
server-side principal authorization, and thread/cache ownership boundaries.
"""

import json
from unittest.mock import MagicMock, patch
import anyio
import pytest
from mcp.client.session import ClientSession

from evidenceflow.cache.manager import ScopedCacheManager
from evidenceflow.cache.validator import InMemoryCorpusDatabase
from evidenceflow.config import Settings, get_settings
from evidenceflow.graph.nodes.cache_gatekeeper import set_cache_manager, set_corpus_database
import evidenceflow.mcp.memory_cache_server as cache_mcp
from evidenceflow.mcp.auth import (
    MCPAuthenticationError,
    issue_mcp_token,
    reset_thread_ownership_registry,
    validate_mcp_transport_security,
    verify_http_authorization_header,
    verify_mcp_token,
)
from evidenceflow.mcp.memory_cache_server import (
    commit_turn_memory,
    lookup_cache,
    mcp,
    query_entity_graph,
    write_cache,
)

TEST_MCP_SECRET = "evidenceflow-prod-hmac-signing-key-2026"


@pytest.fixture(autouse=True)
def isolated_mcp_auth_env(monkeypatch):
    """Isolates cache, corpus DB, thread ownership, and settings per test."""
    reset_thread_ownership_registry()
    cm = ScopedCacheManager()
    corpus_db = InMemoryCorpusDatabase({"chunk1": "h1"})
    set_cache_manager(cm)
    set_corpus_database(corpus_db)

    qdrant = MagicMock()
    qdrant.get_passage.return_value = {
        "status": "success",
        "chunk_id": "chunk1",
        "sha256": "h1",
        "version": "16",
        "doc_name": "runtime.html",
        "section": "Connections",
        "title": "max_connections (integer)",
        "content": "Parameter: max_connections (integer)\n\nThe default is 100.",
    }
    monkeypatch.setattr(cache_mcp, "get_evidence_qdrant_client", lambda: qdrant)
    monkeypatch.setattr(cache_mcp, "_log_audit_step", MagicMock())

    yield cm

    reset_thread_ownership_registry()
    set_cache_manager(None)
    set_corpus_database(None)
    get_settings.cache_clear()


def test_nonlocal_and_production_mcp_refuses_to_start_without_auth_secret(monkeypatch):
    """Non-local transports ('sse', 'streamable-http') and production require valid auth config."""
    with pytest.raises(ValueError, match="MCP_AUTH_SECRET"):
        Settings(MCP_TRANSPORT="streamable-http", MCP_AUTH_SECRET="")

    with pytest.raises(ValueError, match="MCP_AUTH_SECRET"):
        Settings(MCP_TRANSPORT="sse", MCP_AUTH_SECRET="changeme")

    with pytest.raises(ValueError, match="MCP_AUTH_SECRET"):
        Settings(
            APP_ENV="production",
            POSTGRES_PASSWORD="strong_pg_password_123",
            POSTGRES_APP_PASSWORD="strong_app_password_123",
            NEO4J_PASSWORD="strong_neo4j_password_123",
            MCP_AUTH_SECRET="too-short",
        )

    # Local stdio remains valid without secret
    local = Settings(APP_ENV="development", MCP_TRANSPORT="stdio", MCP_AUTH_SECRET="")
    assert local.MCP_TRANSPORT == "stdio"

    monkeypatch.setattr(get_settings(), "MCP_TRANSPORT", "streamable-http")
    monkeypatch.setattr(get_settings(), "MCP_AUTH_SECRET", "")
    monkeypatch.setattr(get_settings(), "MCP_AUTH_TOKENS_JSON", "")
    with pytest.raises(ValueError, match="Security Violation"):
        validate_mcp_transport_security("streamable-http")


def test_hmac_token_issuance_verification_tamper_and_expiry(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "MCP_AUTH_SECRET", TEST_MCP_SECRET)

    token = issue_mcp_token("tenant-alpha", ["planner", "cache_gatekeeper"], secret=TEST_MCP_SECRET, ttl_seconds=120)
    principal = verify_mcp_token(f"Bearer {token}")
    assert principal.principal_id == "tenant-alpha"
    assert principal.roles == {"planner", "cache_gatekeeper"}

    # Tampered signature rejected
    tampered = token[:-4] + ("0000" if token[-4:] != "0000" else "1111")
    with pytest.raises(MCPAuthenticationError, match="signature"):
        verify_mcp_token(tampered)

    # Expired token rejected
    expired = issue_mcp_token("tenant-alpha", ["planner"], secret=TEST_MCP_SECRET, ttl_seconds=-10)
    with pytest.raises(MCPAuthenticationError, match="expired"):
        verify_http_authorization_header(expired)


def test_nonlocal_mcp_blocks_unauthenticated_and_spoofed_role_or_principal(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "MCP_TRANSPORT", "streamable-http")
    monkeypatch.setattr(settings, "MCP_AUTH_SECRET", TEST_MCP_SECRET)

    # 1. Missing token rejected
    unauth = lookup_cache("What is max_connections in v16?", caller_role="admin")
    assert unauth["status"] == "unauthorized"
    assert "AuthenticationRequired" in unauth["error"]

    # 2. Invalid token rejected
    bad = write_cache(
        query="What is max_connections in v16?",
        answer="Default is 100 [^chunk1].",
        citations=[{"passage_id": "chunk1", "chunk_hash": "h1"}],
        caller_role="cache_gatekeeper",
        auth_token="invalid.token",
    )
    assert bad["status"] == "unauthorized"

    # 3. Planner token cannot escalate to admin or cache_gatekeeper via caller_role arg
    planner_tok = issue_mcp_token("svc-planner", ["planner"], secret=TEST_MCP_SECRET)
    escalate = write_cache(
        query="What is max_connections in v16?",
        answer="Default is 100 [^chunk1].",
        citations=[{"passage_id": "chunk1", "chunk_hash": "h1"}],
        caller_role="cache_gatekeeper",
        auth_token=planner_tok,
    )
    assert escalate["status"] == "permission_denied"
    assert "lacks requested role" in escalate["error"]

    # 4. Spoofed caller_id mismatch rejected
    spoof = lookup_cache(
        query="What is max_connections in v16?",
        caller_role="planner",
        caller_id="other-tenant",
        auth_token=planner_tok,
    )
    assert spoof["status"] == "permission_denied"
    assert "does not match authenticated principal" in spoof["error"]


def test_authenticated_cache_and_thread_isolation_across_principals(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "MCP_AUTH_ENABLED", True)
    monkeypatch.setattr(settings, "MCP_AUTH_SECRET", TEST_MCP_SECRET)

    tok_a = issue_mcp_token("tenant-a", ["cache_gatekeeper", "memory_curator", "planner"], secret=TEST_MCP_SECRET)
    tok_b = issue_mcp_token("tenant-b", ["cache_gatekeeper", "memory_curator", "planner"], secret=TEST_MCP_SECRET)
    tok_admin = issue_mcp_token("sec-admin", ["admin"], secret=TEST_MCP_SECRET)

    # 1. Cache scoping per principal: tenant-a write is NOT visible to tenant-b
    w_res = write_cache(
        query="What is max_connections in v16?",
        answer="Default is 100 [^chunk1].",
        citations=[{"passage_id": "chunk1", "chunk_hash": "h1"}],
        version="16",
        caller_role="cache_gatekeeper",
        auth_token=tok_a,
    )
    assert w_res["status"] == "success"

    hit_a = lookup_cache(
        query="What is max_connections in v16?",
        version="16",
        caller_role="planner",
        auth_token=tok_a,
    )
    assert hit_a["status"] == "hit" and hit_a["hit"] is True

    miss_b = lookup_cache(
        query="What is max_connections in v16?",
        version="16",
        caller_role="planner",
        auth_token=tok_b,
    )
    assert miss_b["status"] == "miss" and miss_b["hit"] is False

    # 2. Thread ownership isolation in Neo4j graph tools
    with (
        patch("evidenceflow.mcp.memory_cache_server.neo4j_record_turn", return_value="t1"),
        patch("evidenceflow.mcp.memory_cache_server.get_session_history", return_value=[{"turn_number": 1}]),
    ):
        c_res = commit_turn_memory(
            turn_data={"thread_id": "thread-tenant-a", "turn_number": 1, "question": "q1"},
            caller_role="memory_curator",
            auth_token=tok_a,
        )
        assert c_res["status"] == "success"

        # tenant-b cannot read or overwrite tenant-a's thread
        q_b = query_entity_graph(thread_id="thread-tenant-a", caller_role="planner", auth_token=tok_b)
        assert q_b["status"] == "permission_denied"

        c_b = commit_turn_memory(
            turn_data={"thread_id": "thread-tenant-a", "turn_number": 2, "question": "poison"},
            caller_role="memory_curator",
            auth_token=tok_b,
        )
        assert c_b["status"] == "permission_denied"

        # tenant-a and admin can read
        q_a = query_entity_graph(thread_id="thread-tenant-a", caller_role="planner", auth_token=tok_a)
        assert q_a["status"] == "success"
        q_admin = query_entity_graph(thread_id="thread-tenant-a", caller_role="admin", auth_token=tok_admin)
        assert q_admin["status"] == "success"


def test_static_token_registry_enforces_allowed_threads(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "MCP_AUTH_ENABLED", True)
    monkeypatch.setattr(settings, "MCP_AUTH_SECRET", "")
    monkeypatch.setattr(
        settings,
        "MCP_AUTH_TOKENS_JSON",
        json.dumps({
            "static-tok-1": {
                "principal_id": "worker-1",
                "roles": ["planner"],
                "allowed_threads": ["thread-allowed"],
            }
        }),
    )

    with patch("evidenceflow.mcp.memory_cache_server.get_session_history", return_value=[]):
        ok = query_entity_graph(thread_id="thread-allowed", caller_role="planner", auth_token="static-tok-1")
        assert ok["status"] == "success"

        denied = query_entity_graph(thread_id="thread-forbidden", caller_role="planner", auth_token="static-tok-1")
        assert denied["status"] == "permission_denied"


@pytest.mark.anyio
async def test_mcp_protocol_enforces_auth_token_when_enabled(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "MCP_AUTH_ENABLED", True)
    monkeypatch.setattr(settings, "MCP_AUTH_SECRET", TEST_MCP_SECRET)

    tok = issue_mcp_token("proto-client", ["cache_gatekeeper", "planner"], secret=TEST_MCP_SECRET)

    client_send, server_receive = anyio.create_memory_object_stream(20)
    server_send, client_receive = anyio.create_memory_object_stream(20)

    async with anyio.create_task_group() as tg:
        tg.start_soon(
            mcp._mcp_server.run,
            server_receive,
            server_send,
            mcp._mcp_server.create_initialization_options(),
        )
        async with ClientSession(client_receive, client_send) as session:
            await session.initialize()

            unauth = await session.call_tool(
                "lookup_cache",
                arguments={"query": "What is max_connections in v16?", "caller_role": "planner"},
            )
            assert json.loads(unauth.content[0].text)["status"] == "unauthorized"

            written = await session.call_tool(
                "write_cache",
                arguments={
                    "query": "What is max_connections in v16?",
                    "answer": "Default is 100 [^chunk1].",
                    "citations": [{"passage_id": "chunk1", "chunk_hash": "h1"}],
                    "caller_role": "cache_gatekeeper",
                    "auth_token": tok,
                },
            )
            assert json.loads(written.content[0].text)["status"] == "success"

            hit = await session.call_tool(
                "lookup_cache",
                arguments={
                    "query": "What is max_connections in v16?",
                    "caller_role": "planner",
                    "auth_token": tok,
                },
            )
            assert json.loads(hit.content[0].text)["hit"] is True
        tg.cancel_scope.cancel()
