"""
auth.py: API key authentication for the EvidenceFlow FastAPI service.
Supports X-API-Key or Authorization: Bearer <key>, verified in constant time.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from typing import Any, Dict, Optional, Set

from fastapi import Header, HTTPException, status
from pydantic import BaseModel, Field

from evidenceflow.config import get_settings

PLACEHOLDER_API_KEYS: Set[str] = {
    "changeme",
    "your_api_key_here",
    "dev-api-key",
    "test-api-key",
    "secret",
    "password",
}


class APIPrincipal(BaseModel):
    """Authenticated API caller identity used for authorization and per-user rate limiting."""

    user_id: str
    roles: Set[str] = Field(default_factory=lambda: {"reader"})
    api_key_hash: str = ""


def hash_api_key(raw_key: str) -> str:
    """Returns a SHA-256 hex digest of an API key so raw keys are never stored in Redis."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def validate_api_startup_security(settings: Optional[Any] = None) -> None:
    """Refuses API startup in production mode if API keys are missing or use placeholder/weak values."""
    cfg = settings or get_settings()
    env = str(getattr(cfg, "APP_ENV", "development") or "").strip().lower()
    if env not in {"production", "prod"}:
        return

    registry = load_api_keys(cfg)
    if not registry:
        raise ValueError(
            "Security Violation: Production API startup requires non-placeholder API_KEY or API_KEYS_JSON."
        )
    for k in registry.keys():
        if k.lower() in PLACEHOLDER_API_KEYS or len(k) < 16:
            raise ValueError(
                "Security Violation: Production API startup refuses placeholder or weak API keys (<16 chars)."
            )


def load_api_keys(settings: Optional[Any] = None) -> Dict[str, APIPrincipal]:
    """Loads configured API keys from API_KEYS_JSON and/or API_KEY."""
    cfg = settings or get_settings()
    registry: Dict[str, APIPrincipal] = {}

    raw_json = (getattr(cfg, "API_KEYS_JSON", "") or "").strip()
    if raw_json:
        parsed = json.loads(raw_json)
        if not isinstance(parsed, dict):
            raise ValueError("API_KEYS_JSON must be a JSON object mapping api_key -> user metadata.")
        for key, meta in parsed.items():
            clean_key = str(key).strip()
            if not clean_key:
                continue
            if isinstance(meta, str):
                registry[clean_key] = APIPrincipal(user_id=meta.strip() or "api_user")
            elif isinstance(meta, dict):
                uid = str(meta.get("user_id") or meta.get("principal_id") or "").strip()
                roles_raw = meta.get("roles") or ["reader"]
                roles = {str(r).strip().lower() for r in roles_raw if str(r).strip()}
                if uid:
                    registry[clean_key] = APIPrincipal(user_id=uid, roles=roles or {"reader"})

    single_key = (getattr(cfg, "API_KEY", "") or "").strip()
    if single_key and single_key not in registry:
        registry[single_key] = APIPrincipal(user_id="default_api_user", roles={"reader", "admin"})

    return registry


def extract_bearer_or_api_key(
    x_api_key: Optional[str] = None,
    authorization: Optional[str] = None,
) -> Optional[str]:
    if x_api_key and x_api_key.strip():
        return x_api_key.strip()
    if authorization and authorization.strip():
        raw = authorization.strip()
        if raw.lower().startswith("bearer "):
            token = raw[7:].strip()
            return token or None
    return None


def verify_api_key(raw_key: Optional[str], settings: Optional[Any] = None) -> APIPrincipal:
    """Verifies an API key in constant time; fails closed when missing or unconfigured."""
    if not raw_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Supply X-API-Key or Authorization: Bearer <key>.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        registry = load_api_keys(settings)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Invalid API key configuration: {exc}",
        ) from exc

    if not registry:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API authentication is not configured (no valid API keys registered).",
            headers={"WWW-Authenticate": "Bearer"},
        )

    matched: Optional[APIPrincipal] = None
    for candidate_key, principal in registry.items():
        if hmac.compare_digest(raw_key, candidate_key):
            matched = principal.model_copy(update={"api_key_hash": hash_api_key(raw_key)})
    if matched is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return matched


async def require_api_key(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> APIPrincipal:
    """FastAPI dependency enforcing API key authentication."""
    raw = extract_bearer_or_api_key(x_api_key=x_api_key, authorization=authorization)
    return verify_api_key(raw)
