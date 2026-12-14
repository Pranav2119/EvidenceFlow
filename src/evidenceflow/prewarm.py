"""One-shot prewarm runner for EvidenceFlow example queries.

Checks `/v1/cache/probe` before calling `/v1/query` so restarts never spend
live Gemini quota on questions that are already cached in Redis.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from typing import Any, Callable, Dict, List, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from evidenceflow.ui.client import DEFAULT_API_URL, EXAMPLE_QUESTIONS, get_server_api_key

logger = logging.getLogger(__name__)


def _http_post_json(
    url: str,
    api_key: str,
    payload: Dict[str, Any],
    *,
    timeout_seconds: float = 60.0,
) -> Dict[str, Any]:
    req = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-API-Key": api_key,
        },
        method="POST",
    )
    with urlopen(req, timeout=timeout_seconds) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_prewarm(
    *,
    api_url: Optional[str] = None,
    api_key: Optional[str] = None,
    examples: Optional[List[Dict[str, Optional[str]]]] = None,
    post_json: Optional[Callable[[str, str, Dict[str, Any]], Dict[str, Any]]] = None,
    timeout_seconds: float = 60.0,
) -> Dict[str, Any]:
    """Probes cache for each example query and warms uncached entries via `/v1/query`."""
    base = (api_url or os.getenv("EVIDENCEFLOW_API_URL") or DEFAULT_API_URL).strip().rstrip("/")
    key = (api_key if api_key is not None else get_server_api_key()).strip()
    if not key:
        raise ValueError("API_KEY is not configured for prewarm.")

    items = list(examples if examples is not None else EXAMPLE_QUESTIONS)
    caller = post_json or (lambda u, k, p: _http_post_json(u, k, p, timeout_seconds=timeout_seconds))

    results: List[Dict[str, Any]] = []
    skipped_cached = 0
    warmed = 0
    failed = 0

    for item in items:
        label = item.get("label") or "example"
        query = (item.get("query") or "").strip()
        version = item.get("version")
        if not query:
            continue

        probe_payload: Dict[str, Any] = {"query": query}
        if version:
            probe_payload["version"] = version

        try:
            probe_res = caller(f"{base}/v1/cache/probe", key, probe_payload)
            if bool(probe_res.get("cached")):
                skipped_cached += 1
                logger.info("Prewarm [%s] -> CACHE HIT (skipped /v1/query, 0 Gemini calls)", label)
                results.append({"label": label, "action": "skipped_cached", "cached": True})
                continue

            query_payload: Dict[str, Any] = {
                "query": query,
                "enable_cache": True,
                "enable_memory": False,
            }
            if version:
                query_payload["version"] = version

            q_res = caller(f"{base}/v1/query", key, query_payload)
            warmed += 1
            logger.info(
                "Prewarm [%s] -> WARMED (cache_hit=%s, abstained=%s, mode=%s)",
                label,
                q_res.get("cache_hit"),
                q_res.get("is_abstained"),
                q_res.get("synthesis_mode"),
            )
            results.append({
                "label": label,
                "action": "queried",
                "cache_hit": bool(q_res.get("cache_hit")),
                "is_abstained": bool(q_res.get("is_abstained")),
                "synthesis_mode": q_res.get("synthesis_mode"),
            })
        except (HTTPError, URLError, TimeoutError, Exception) as exc:
            failed += 1
            logger.error("Prewarm [%s] -> ERROR (%s)", label, exc)
            results.append({"label": label, "action": "error", "error": str(exc)})

    summary = {
        "total": len(results),
        "skipped_cached": skipped_cached,
        "warmed": warmed,
        "failed": failed,
        "results": results,
    }
    return summary


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    summary = run_prewarm()
    print(json.dumps(summary, indent=2))
    return 1 if summary["failed"] > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
