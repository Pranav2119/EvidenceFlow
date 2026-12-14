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
        "streamlit",
        "caddy",
        "backup",
    }
    assert expected_services.issubset(services.keys())

    total_mib = 0
    for name, svc in services.items():
        assert svc.get("restart") == "unless-stopped", f"{name} missing restart policy"
        assert "mem_limit" in svc, f"{name} missing mem_limit"
        total_mib += _parse_mem_mib(svc["mem_limit"])

    # Entire stack must stay strictly under 8 GB (8192 MiB)
    assert total_mib < 8192, f"Total mem_limit {total_mib} MiB exceeds 8 GB"

    # Only caddy may bind a non-loopback public port (443 only)
    for name, svc in services.items():
        ports = [str(p) for p in svc.get("ports", [])]
        if name == "caddy":
            assert ports == ["443:443", "443:443/udp"]
        else:
            for p in ports:
                assert p.startswith("127.0.0.1:"), f"Service {name} exposes non-loopback port {p}"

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
    assert "reverse_proxy streamlit:8501" in caddyfile
    assert "app:8000" not in caddyfile
    assert "/metrics" not in caddyfile

    backup_sh = (ROOT / "scripts" / "backup.sh").read_text(encoding="utf-8")
    assert "pg_dump" in backup_sh
    assert "/neo4j_data" in backup_sh

    deploy_doc = (ROOT / "docs" / "deploy-oracle.md").read_text(encoding="utf-8")
    for required in ["22", "443", "docker compose up -d --wait", ".env", "git clone"]:
        assert required in deploy_doc

    script_doc = (ROOT / "docs" / "demo-script-90s.md").read_text(encoding="utf-8")
    assert "90-Second" in script_doc
    assert "VERSION_MISSING" in script_doc
    assert "PROMPT_INJECTION" in script_doc
    assert "Cache" in script_doc
