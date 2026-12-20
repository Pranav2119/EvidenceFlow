"""Tests verifying Oracle Cloud ARM64 deployment configuration, network isolation, and memory budget."""

from __future__ import annotations

from pathlib import Path
import re

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _parse_mem_mib(raw: str) -> int:
    text = str(raw).strip().lower()
    m = re.fullmatch(r"(\d+)\s*([mg])", text)
    assert m, f"Unexpected mem_limit format: {raw!r}"
    val = int(m.group(1))
    return val * 1024 if m.group(2) == "g" else val


def test_compose_oracle_memory_limits_restart_and_network_isolation():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]

    expected_services = {
        "postgres",
        "qdrant",
        "neo4j",
        "redis",
        "redis-security",
        "app",
        "prewarm",
        "streamlit",
        "caddy",
        "backup",
    }
    assert expected_services.issubset(services.keys())

    total_mib = 0
    for name, svc in services.items():
        if name == "prewarm":
            assert svc.get("restart") == "no", "prewarm must be a one-shot service (restart: 'no')"
        else:
            assert svc.get("restart") == "unless-stopped", f"{name} missing restart policy"
        assert "mem_limit" in svc, f"{name} missing mem_limit"
        total_mib += _parse_mem_mib(svc["mem_limit"])

        # Every service must have json-file log rotation configured (10m x 3)
        logging_cfg = svc.get("logging") or {}
        assert logging_cfg.get("driver") == "json-file", f"{name} missing json-file logging driver"
        log_opts = logging_cfg.get("options") or {}
        assert log_opts.get("max-size") == "10m", f"{name} missing max-size: 10m"
        assert str(log_opts.get("max-file")) == "3", f"{name} missing max-file: 3"

    # Entire stack must stay strictly under 8 GB (8192 MiB)
    assert total_mib < 8192, f"Total mem_limit {total_mib} MiB exceeds 8 GB"

    # Only caddy may bind a non-loopback public port (80 and 443)
    for name, svc in services.items():
        ports = [str(p) for p in svc.get("ports", [])]
        if name == "caddy":
            assert ports == ["80:80", "443:443", "443:443/udp"]
        else:
            for p in ports:
                assert p.startswith("127.0.0.1:"), f"Service {name} exposes non-loopback port {p}"

    assert _parse_mem_mib(services["backup"]["mem_limit"]) == 512
    assert _parse_mem_mib(services["prewarm"]["mem_limit"]) == 128
    assert services["prewarm"]["depends_on"]["app"]["condition"] == "service_healthy"
    assert services["prewarm"]["command"] == ["python", "-m", "evidenceflow.prewarm"]
    assert services["caddy"]["environment"]["DOMAIN"].startswith("${DOMAIN")
    assert "${DEMO_DAILY_QUERY_CAP" in services["app"]["environment"]["DEMO_DAILY_QUERY_CAP"]
    assert "${DEMO_DAILY_GEMINI_CALL_CAP" in services["app"]["environment"]["DEMO_DAILY_GEMINI_CALL_CAP"]

    # Neo4j explicit heap and pagecache
    neo_env = services["neo4j"]["environment"]
    assert "NEO4J_server_memory_heap_initial__size" in neo_env
    assert "NEO4J_server_memory_heap_max__size" in neo_env
    assert "NEO4J_server_memory_pagecache_size" in neo_env

    # Streamlit internal network + server-only API key + DEMO_MODE=true
    st_env = services["streamlit"]["environment"]
    assert st_env["EVIDENCEFLOW_API_URL"] == "http://app:8000"
    assert st_env["DEMO_MODE"] == "true"
    assert "${API_KEY" in st_env["API_KEY"]
    assert "ports" not in services["streamlit"]


def test_caddyfile_backup_script_and_oracle_docs_exist():
    caddyfile = (ROOT / "Caddyfile").read_text(encoding="utf-8")
    assert "{$DOMAIN:localhost}" in caddyfile
    assert "request_body" in caddyfile
    assert "max_size" in caddyfile
    assert "reverse_proxy streamlit:8501" in caddyfile
    assert "disable_redirects" not in caddyfile
    assert "app:8000" not in caddyfile
    assert "/metrics" not in caddyfile

    backup_sh = (ROOT / "scripts" / "backup.sh").read_text(encoding="utf-8")
    assert "pg_dump" in backup_sh
    assert "/neo4j_data" in backup_sh

    prewarm_sh = (ROOT / "scripts" / "prewarm.sh").read_text(encoding="utf-8")
    assert "/v1/query" in prewarm_sh
    assert "shared_buffers" in prewarm_sh

    deploy_doc = (ROOT / "docs" / "deploy-oracle.md").read_text(encoding="utf-8")
    for required in ["22", "80", "443", "DuckDNS", "iptables", "openssl rand", "scp", "docker compose up -d --wait"]:
        assert required in deploy_doc

    script_doc = (ROOT / "docs" / "demo-script-90s.md").read_text(encoding="utf-8")
    assert "90-Second" in script_doc
    assert "VERSION_MISSING" in script_doc
    assert "PROMPT_INJECTION" in script_doc
    assert "Cache" in script_doc


def test_production_env_defaults_log_query_text_off_and_refuses_placeholders():
    import pytest
    from evidenceflow.config import Settings

    # Production refuses placeholder secrets
    with pytest.raises(ValueError, match="Security Violation"):
        Settings(
            _env_file=None,
            APP_ENV="production",
            POSTGRES_PASSWORD="evidenceflow_dev_secret",
        )

    # Valid strong production secrets succeed and default LOG_QUERY_TEXT to off
    prod = Settings(
        _env_file=None,
        APP_ENV="production",
        POSTGRES_PASSWORD="strong_pg_password_123456",
        POSTGRES_APP_PASSWORD="strong_app_password_123456",
        NEO4J_PASSWORD="strong_neo_password_123456",
        REDIS_PASSWORD="strong_redis_password_123456",
        REDIS_SECURITY_PASSWORD="strong_sec_password_123456",
        QDRANT_API_KEY="strong_qdrant_key_123456",
        API_KEY="strong_api_key_1234567890",
        MCP_AUTH_SECRET="strong_mcp_secret_1234567890",
    )
    assert prod.should_log_query_text() is False
    assert prod.DEMO_DAILY_QUERY_CAP == 150
    assert prod.DEMO_DAILY_GEMINI_CALL_CAP == 200
    assert prod.DEMO_LLM_TIMEOUT_SECONDS == 20.0
    assert prod.DEMO_LLM_MAX_RETRIES == 1


def test_phase10_env_example_docs_compose_and_nightly_contract():
    import json

    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "DEMO_DAILY_QUERY_CAP=100" in env_example
    assert "DEMO_DAILY_GEMINI_CALL_CAP=200" in env_example
    assert "DEMO_LLM_TIMEOUT_SECONDS=20" in env_example
    assert "DEMO_LLM_MAX_RETRIES=1" in env_example
    assert "DEMO_REQUEST_GEMINI_DEADLINE_SECONDS=20" in env_example
    assert "DEMO_FALLBACK_POLICY=abstain" in env_example

    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    app_env = compose["services"]["app"]["environment"]
    assert "${DEMO_LLM_TIMEOUT_SECONDS" in app_env["DEMO_LLM_TIMEOUT_SECONDS"]
    assert "${DEMO_LLM_MAX_RETRIES" in app_env["DEMO_LLM_MAX_RETRIES"]
    assert "${DEMO_REQUEST_GEMINI_DEADLINE_SECONDS" in app_env["DEMO_REQUEST_GEMINI_DEADLINE_SECONDS"]
    assert "${DEMO_FALLBACK_POLICY" in app_env["DEMO_FALLBACK_POLICY"]

    known_lim = (ROOT / "docs" / "known-limitations.md").read_text(encoding="utf-8")
    assert "how many passages reach Gemini" in known_lim
    assert "RERANKER_CANDIDATE_POOL" in known_lim and "4" in known_lim
    assert "RETRIEVAL_TRIM_TAIL" in known_lim and "false" in known_lim

    nightly_yml = (ROOT / ".github" / "workflows" / "nightly-gemini.yml").read_text(encoding="utf-8")
    assert "exit 1" in nightly_yml
    assert "has_key" not in nightly_yml
    assert "fallback_cases_count" in nightly_yml
    assert "gemini_logical_calls_used" in nightly_yml
    assert "gemini_model" in nightly_yml
    assert "<= 25" in nightly_yml
    assert "actions/checkout@v7" in nightly_yml
    assert "astral-sh/setup-uv@v10.4.2" in nightly_yml

    ci_yml = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "actions/checkout@v7" in ci_yml
    assert "actions/cache/restore@v6" in ci_yml
    assert "actions/upload-artifact@v7" in ci_yml
    assert "astral-sh/setup-uv@v10.4.2" in ci_yml

    nightly_data = json.loads((ROOT / "data" / "benchmarks" / "nightly_gemini_subset_10.json").read_text(encoding="utf-8"))
    ids = {c["id"] for c in nightly_data["cases"]}
    assert {"d22", "d25", "ind_cv_011", "kn_fsync_default", "d30", "d40", "d36"}.issubset(ids)
    assert len(nightly_data["cases"]) == 17
