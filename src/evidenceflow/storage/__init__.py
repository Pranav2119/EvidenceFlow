"""
storage: Storage interfaces for PostgreSQL, Qdrant, and vector collections.
"""

from qdrant_client import QdrantClient as _QdrantClient
from evidenceflow.config import get_settings


def get_qdrant_client() -> _QdrantClient:
    """
    Shared factory returning a QdrantClient configured from settings.
    D2-5: Centralises the 3-parameter construction so a single change covers all callers.
    """
    settings = get_settings()
    api_key = (getattr(settings, "QDRANT_API_KEY", "") or "").strip() or None
    return _QdrantClient(
        host=settings.QDRANT_HOST,
        port=settings.QDRANT_PORT,
        api_key=api_key,
        https=False,
        check_compatibility=False,
        timeout=15.0,
    )

