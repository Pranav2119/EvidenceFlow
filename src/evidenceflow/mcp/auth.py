"""
auth.py: Transport-agnostic authentication and server-side principal authorization
for EvidenceFlow MCP servers.

In trusted local stdio development/test mode (`MCP_TRANSPORT=stdio` and `APP_ENV!=production`
with `MCP_AUTH_ENABLED` unset/False), existing role-routing checks remain backward compatible.
For any non-local transport (`sse`, `streamable-http`), production environment, or when
`MCP_AUTH_ENABLED=True`, callers MUST present a verified HMAC-signed or registered static
bearer token; caller-supplied `caller_role` / `caller_id` arguments can never escalate
privileges or spoof another principal.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import threading
import time
from typing import Any, Dict, Optional, Sequence, Set, Tuple
from pydantic import BaseModel, Field

from evidenceflow.config import get_settings

PLACEHOLDER_MCP_SECRETS: Set[str] = {
    "changeme",
    "secret",
    "password",
    "test-secret",
    "evidenceflow-dev-mcp-secret",
    "your_mcp_secret_here",
}


class MCPAuthenticationError(PermissionError):
    """Raised when non-local/protected MCP invocation lacks a valid verified token."""


class MCPAuthPrincipal(BaseModel):
    """Server-verified principal identity and capabilities bound to a token."""

    principal_id: str
    roles: Set[str] = Field(default_factory=set)
    allowed_threads: Optional[Set[str]] = None


# Thread-safe in-process ownership registry for server-side thread isolation
_THREAD_LOCK = threading.RLock()
_THREAD_OWNERS: Dict[str, str] = {}


def reset_thread_ownership_registry() -> None:
    """Clears the in-process thread ownership map (intended for test isolation)."""
    with _THREAD_LOCK:
        _THREAD_OWNERS.clear()


def _normalized_transport(transport: Optional[str] = None) -> str:
    raw = transport if transport is not None else getattr(get_settings(), "MCP_TRANSPORT", "stdio")
    return (raw or "stdio").strip().lower()


def is_mcp_auth_required(transport: Optional[str] = None) -> bool:
    """Returns True when non-local transport, production env, or explicit config requires auth."""
    settings = get_settings()
    if settings.MCP_AUTH_ENABLED is True:
        return True
    if _normalized_transport(transport) != "stdio":
        return True
    if str(settings.APP_ENV).strip().lower() in ("production", "prod"):
        return True
    return False


def _load_static_tokens() -> Dict[str, MCPAuthPrincipal]:
    raw_json = getattr(get_settings(), "MCP_AUTH_TOKENS_JSON", "") or ""
    if not raw_json.strip():
        return {}
    try:
        parsed = json.loads(raw_json)
    except Exception as exc:
        raise MCPAuthenticationError(f"Malformed MCP_AUTH_TOKENS_JSON configuration: {exc}") from exc
    if not isinstance(parsed, dict):
        raise MCPAuthenticationError("MCP_AUTH_TOKENS_JSON must be a JSON object mapping token -> principal metadata.")
    registry: Dict[str, MCPAuthPrincipal] = {}
    for tok, meta in parsed.items():
        if not isinstance(tok, str) or not tok.strip() or not isinstance(meta, dict):
            continue
        pid = str(meta.get("principal_id", "")).strip()
        roles_raw = meta.get("roles") or []
        roles = {str(r).strip().lower() for r in roles_raw if str(r).strip()}
        threads_raw = meta.get("allowed_threads")
        allowed_threads = (
            {str(t).strip() for t in threads_raw if str(t).strip()}
            if isinstance(threads_raw, list)
            else None
        )
        if pid and roles:
            registry[tok.strip()] = MCPAuthPrincipal(
                principal_id=pid,
                roles=roles,
                allowed_threads=allowed_threads,
            )
    return registry


def _has_valid_signing_secret() -> bool:
    secret = (getattr(get_settings(), "MCP_AUTH_SECRET", "") or "").strip()
    return len(secret) >= 16 and secret.lower() not in PLACEHOLDER_MCP_SECRETS


def validate_mcp_transport_security(transport: Optional[str] = None) -> None:
    """
    Fail-closed startup guard for non-local or production MCP server transport.
    Refuses to start if authentication is required without a non-placeholder signing secret
    or registered static token table.
    """
    if not is_mcp_auth_required(transport):
        return
    has_secret = _has_valid_signing_secret()
    has_static = bool(_load_static_tokens())
    if not has_secret and not has_static:
        raise ValueError(
            "Security Violation: Non-local or production MCP exposure requires a non-placeholder "
            "MCP_AUTH_SECRET (>= 16 chars) or MCP_AUTH_TOKENS_JSON."
        )


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


def issue_mcp_token(
    principal_id: str,
    roles: Sequence[str],
    *,
    secret: Optional[str] = None,
    ttl_seconds: int = 3600,
    allowed_threads: Optional[Sequence[str]] = None,
) -> str:
    """Issues an HMAC-SHA256 signed bearer token bound to principal_id and roles."""
    signing_secret = (secret if secret is not None else getattr(get_settings(), "MCP_AUTH_SECRET", "")).strip()
    if len(signing_secret) < 16 or signing_secret.lower() in PLACEHOLDER_MCP_SECRETS:
        raise ValueError("Cannot issue MCP token: MCP_AUTH_SECRET must be >= 16 non-placeholder characters.")
    clean_pid = principal_id.strip()
    clean_roles = sorted({str(r).strip().lower() for r in roles if str(r).strip()})
    if not clean_pid or not clean_roles:
        raise ValueError("principal_id and at least one role are required.")
    payload: Dict[str, Any] = {
        "sub": clean_pid,
        "roles": clean_roles,
        "exp": int(time.time()) + int(ttl_seconds),
    }
    if allowed_threads is not None:
        payload["threads"] = [str(t).strip() for t in allowed_threads if str(t).strip()]
    encoded = _b64url_encode(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(signing_secret.encode("utf-8"), encoded.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{encoded}.{sig}"


def verify_mcp_token(token: Optional[str]) -> MCPAuthPrincipal:
    """Verifies a static or HMAC-signed MCP bearer token and returns the server principal."""
    if not token or not isinstance(token, str) or not token.strip():
        raise MCPAuthenticationError("AuthenticationRequired: missing MCP auth token.")

    raw = token.strip()
    if raw.lower().startswith("bearer "):
        raw = raw[7:].strip()
    if not raw:
        raise MCPAuthenticationError("AuthenticationRequired: empty bearer token.")

    # 1. Constant-time scan against registered static tokens if configured
    static_tokens = _load_static_tokens()
    matched_principal: Optional[MCPAuthPrincipal] = None
    for candidate_tok, candidate_principal in static_tokens.items():
        if hmac.compare_digest(raw, candidate_tok):
            matched_principal = candidate_principal
    if matched_principal is not None:
        return matched_principal

    # 2. Verify HMAC-SHA256 signed token
    if not _has_valid_signing_secret():
        raise MCPAuthenticationError("AuthenticationFailed: invalid MCP token or missing MCP_AUTH_SECRET.")

    if "." not in raw:
        raise MCPAuthenticationError("AuthenticationFailed: malformed MCP token.")
    encoded_payload, sig_hex = raw.rsplit(".", 1)
    secret = get_settings().MCP_AUTH_SECRET.strip()
    expected_sig = hmac.new(secret.encode("utf-8"), encoded_payload.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig_hex.lower(), expected_sig.lower()):
        raise MCPAuthenticationError("AuthenticationFailed: invalid MCP token signature.")

    try:
        payload = json.loads(_b64url_decode(encoded_payload).decode("utf-8"))
    except Exception as exc:
        raise MCPAuthenticationError("AuthenticationFailed: malformed MCP token payload.") from exc

    exp = payload.get("exp")
    if not isinstance(exp, (int, float)) or exp <= time.time():
        raise MCPAuthenticationError("AuthenticationFailed: expired MCP token.")

    principal_id = str(payload.get("sub", "")).strip()
    roles = {str(r).strip().lower() for r in (payload.get("roles") or []) if str(r).strip()}
    if not principal_id or not roles:
        raise MCPAuthenticationError("AuthenticationFailed: token missing principal or roles.")

    threads_raw = payload.get("threads")
    allowed_threads = (
        {str(t).strip() for t in threads_raw if str(t).strip()}
        if isinstance(threads_raw, list)
        else None
    )
    return MCPAuthPrincipal(principal_id=principal_id, roles=roles, allowed_threads=allowed_threads)


def authorize_mcp_call(
    allowed_roles: Set[str],
    operation: str,
    *,
    caller_role: Optional[str],
    caller_id: Optional[str] = None,
    auth_token: Optional[str] = None,
    transport: Optional[str] = None,
) -> Tuple[Optional[MCPAuthPrincipal], Optional[Dict[str, Any]], str]:
    """
    Authorizes an MCP tool call.
    Returns (verified_principal_or_None, error_response_or_None, effective_role).
    """
    auth_required = is_mcp_auth_required(transport)
    has_token = bool(auth_token and isinstance(auth_token, str) and auth_token.strip())

    if not auth_required and not has_token:
        role_str = (caller_role or "").strip().lower()
        if role_str not in allowed_roles:
            return (
                None,
                {
                    "status": "permission_denied",
                    "error": f"PermissionDenied: {caller_role or 'anonymous'} cannot {operation}",
                },
                caller_role or "anonymous",
            )
        return None, None, role_str

    # Authenticated path: token is mandatory and server-verified principal governs permissions.
    try:
        principal = verify_mcp_token(auth_token)
    except MCPAuthenticationError as exc:
        return (
            None,
            {
                "status": "unauthorized",
                "error": str(exc),
            },
            "unauthenticated",
        )

    # Prevent spoofing a different principal via caller_id
    clean_caller_id = (caller_id or "").strip()
    if clean_caller_id and clean_caller_id != "default_caller" and clean_caller_id != principal.principal_id:
        return (
            principal,
            {
                "status": "permission_denied",
                "error": (
                    f"PermissionDenied: caller_id '{clean_caller_id}' does not match "
                    f"authenticated principal '{principal.principal_id}'"
                ),
            },
            "spoofed_caller",
        )

    requested_role = (caller_role or "").strip().lower()
    if requested_role:
        if requested_role not in principal.roles:
            return (
                principal,
                {
                    "status": "permission_denied",
                    "error": (
                        f"PermissionDenied: principal '{principal.principal_id}' lacks "
                        f"requested role '{requested_role}' to {operation}"
                    ),
                },
                requested_role,
            )
        if requested_role not in allowed_roles:
            return (
                principal,
                {
                    "status": "permission_denied",
                    "error": f"PermissionDenied: {requested_role} cannot {operation}",
                },
                requested_role,
            )
        return principal, None, requested_role

    matching_roles = sorted(principal.roles & allowed_roles)
    if not matching_roles:
        return (
            principal,
            {
                "status": "permission_denied",
                "error": (
                    f"PermissionDenied: principal '{principal.principal_id}' "
                    f"roles {sorted(principal.roles)} cannot {operation}"
                ),
            },
            ",".join(sorted(principal.roles)) or "anonymous",
        )
    return principal, None, matching_roles[0]


def check_and_bind_thread_access(
    principal: Optional[MCPAuthPrincipal],
    thread_id: str,
) -> Optional[Dict[str, Any]]:
    """
    Enforces server-side principal-to-thread ownership when authenticated.
    Returns None when permitted, or a permission_denied envelope on cross-tenant access.
    """
    if principal is None:
        return None
    if "admin" in principal.roles:
        return None
    clean_thread = (thread_id or "").strip()
    if not clean_thread:
        return {
            "status": "permission_denied",
            "error": "PermissionDenied: thread_id is required for authenticated thread access",
        }
    if principal.allowed_threads is not None and clean_thread not in principal.allowed_threads:
        return {
            "status": "permission_denied",
            "error": (
                f"PermissionDenied: principal '{principal.principal_id}' is not authorized "
                f"for thread '{clean_thread}'"
            ),
        }
    with _THREAD_LOCK:
        owner = _THREAD_OWNERS.get(clean_thread)
        if owner is None:
            _THREAD_OWNERS[clean_thread] = principal.principal_id
            return None
        if owner != principal.principal_id:
            return {
                "status": "permission_denied",
                "error": (
                    f"PermissionDenied: principal '{principal.principal_id}' cannot access "
                    f"thread '{clean_thread}' owned by another principal"
                ),
            }
    return None


def verify_http_authorization_header(authorization_header: Optional[str]) -> MCPAuthPrincipal:
    """Validates an HTTP Authorization header for non-local SSE/HTTP MCP transports."""
    return verify_mcp_token(authorization_header)


def run_mcp_server_with_transport_guard(
    mcp_server: Any,
    server_name: str,
    server_logger: Any,
    argv: Optional[Sequence[str]] = None,
) -> None:
    """
    Shared MCP entrypoint enforcing fail-closed auth configuration before starting
    any non-local ('sse' or 'streamable-http') or production transport.
    """
    import argparse

    parser = argparse.ArgumentParser(description=f"Run {server_name} FastMCP server.")
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse", "streamable-http"],
        default=None,
        help="MCP transport mode (defaults to settings.MCP_TRANSPORT / 'stdio').",
    )
    args, _ = parser.parse_known_args(list(argv) if argv is not None else None)
    chosen_transport = _normalized_transport(args.transport)
    if chosen_transport not in {"stdio", "sse", "streamable-http"}:
        raise ValueError(f"Unsupported MCP transport: {chosen_transport!r}")

    validate_mcp_transport_security(chosen_transport)
    server_logger.info(
        "Starting %s on %s transport (auth_required=%s)...",
        server_name,
        chosen_transport,
        is_mcp_auth_required(chosen_transport),
    )
    mcp_server.run(transport=chosen_transport)

