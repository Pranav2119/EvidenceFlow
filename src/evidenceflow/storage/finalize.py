"""
finalize.py: Durable execution finalization with idempotency keys and explicit fail-closed
vs best-effort audit persistence policies.
"""

import logging
from typing import Any, Dict, Literal, Optional, Protocol
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

DurabilityPolicy = Literal["fail_closed", "best_effort"]


class FinalizationResult(BaseModel):
    """Outcome of durable finalization prior to delivering an answer."""

    delivered: bool
    replayed: bool = False
    status: Literal["COMMITTED", "REPLAYED", "DURABILITY_FAILED", "DEGRADED_COMMIT"]
    execution_id: str
    idempotency_key: str
    response_payload: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None


class FinalizationBackend(Protocol):
    def get_delivery(self, idempotency_key: str) -> Optional[Dict[str, Any]]:
        ...

    def commit_turn_and_delivery(
        self,
        execution_id: str,
        idempotency_key: str,
        thread_id: str,
        turn_id: str,
        turn_number: int,
        target_version: str,
        query: str,
        draft_answer: str,
        is_abstained: bool,
        abstention_code: Optional[str],
        abstention_reason: Optional[str],
        response_payload: Dict[str, Any],
    ) -> None:
        ...


class InMemoryFinalizationBackend:
    """Thread-safe in-memory backend for idempotency and fault-injection tests."""

    def __init__(self, fail_on_commit: bool = False):
        self.fail_on_commit = fail_on_commit
        self.deliveries: Dict[str, Dict[str, Any]] = {}
        self.turns: Dict[str, Dict[str, Any]] = {}

    def get_delivery(self, idempotency_key: str) -> Optional[Dict[str, Any]]:
        return self.deliveries.get(idempotency_key)

    def commit_turn_and_delivery(
        self,
        execution_id: str,
        idempotency_key: str,
        thread_id: str,
        turn_id: str,
        turn_number: int,
        target_version: str,
        query: str,
        draft_answer: str,
        is_abstained: bool,
        abstention_code: Optional[str],
        abstention_reason: Optional[str],
        response_payload: Dict[str, Any],
    ) -> None:
        if self.fail_on_commit:
            raise RuntimeError("Simulated PostgreSQL commit failure")
        if idempotency_key in self.deliveries:
            return
        self.turns[turn_id] = {
            "turn_id": turn_id,
            "thread_id": thread_id,
            "turn_number": turn_number,
            "target_version": target_version,
            "query": query,
            "draft_answer": draft_answer,
            "is_abstained": is_abstained,
            "abstention_code": abstention_code,
            "abstention_reason": abstention_reason,
        }
        self.deliveries[idempotency_key] = {
            "execution_id": execution_id,
            "idempotency_key": idempotency_key,
            "thread_id": thread_id,
            "turn_id": turn_id,
            "status": "COMMITTED",
            "response_payload": dict(response_payload),
        }


class PostgresFinalizationBackend:
    """PostgreSQL implementation committing turns and execution_deliveries in one transaction."""

    def __init__(self, connection_pool=None):
        self._pool = connection_pool

    def _get_pool(self):
        if self._pool is None:
            from evidenceflow.storage.ledger import get_connection_pool
            self._pool = get_connection_pool(use_app_role=True)
        return self._pool

    def get_delivery(self, idempotency_key: str) -> Optional[Dict[str, Any]]:
        pool = self._get_pool()
        with pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT execution_id, idempotency_key, thread_id, turn_id::text AS turn_id,
                           status, response_payload
                    FROM execution_deliveries
                    WHERE idempotency_key = %s;
                    """,
                    (idempotency_key,),
                )
                row = cur.fetchone()
                return dict(row) if row else None

    def commit_turn_and_delivery(
        self,
        execution_id: str,
        idempotency_key: str,
        thread_id: str,
        turn_id: str,
        turn_number: int,
        target_version: str,
        query: str,
        draft_answer: str,
        is_abstained: bool,
        abstention_code: Optional[str],
        abstention_reason: Optional[str],
        response_payload: Dict[str, Any],
    ) -> None:
        import json

        pool = self._get_pool()
        with pool.connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO turns (
                            turn_id, thread_id, turn_number, target_version,
                            query, draft_answer, is_abstained, abstention_code, abstention_reason
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (turn_id) DO NOTHING;
                        """,
                        (
                            turn_id,
                            thread_id,
                            turn_number,
                            target_version,
                            query,
                            draft_answer,
                            is_abstained,
                            abstention_code,
                            abstention_reason,
                        ),
                    )
                    cur.execute(
                        """
                        INSERT INTO execution_deliveries (
                            idempotency_key, execution_id, thread_id, turn_id, status, response_payload
                        ) VALUES (%s, %s, %s, %s, %s, %s)
                        ON CONFLICT (idempotency_key) DO NOTHING;
                        """,
                        (
                            idempotency_key,
                            execution_id,
                            thread_id,
                            turn_id,
                            "COMMITTED",
                            json.dumps(response_payload),
                        ),
                    )


def finalize_turn_execution(
    execution_id: str,
    idempotency_key: str,
    thread_id: str,
    turn_id: str,
    turn_number: int,
    target_version: str,
    query: str,
    draft_answer: str,
    is_abstained: bool,
    abstention_code: Optional[str],
    abstention_reason: Optional[str],
    response_payload: Dict[str, Any],
    backend: FinalizationBackend,
    policy: DurabilityPolicy = "fail_closed",
) -> FinalizationResult:
    """
    Atomically commits turn audit + durable delivery record, supporting idempotent replay.
    Under 'fail_closed', persistence failure prevents false-success delivery.
    """
    try:
        existing = backend.get_delivery(idempotency_key)
        if existing is not None:
            return FinalizationResult(
                delivered=True,
                replayed=True,
                status="REPLAYED",
                execution_id=existing.get("execution_id", execution_id),
                idempotency_key=idempotency_key,
                response_payload=existing.get("response_payload", response_payload),
            )

        backend.commit_turn_and_delivery(
            execution_id=execution_id,
            idempotency_key=idempotency_key,
            thread_id=thread_id,
            turn_id=turn_id,
            turn_number=turn_number,
            target_version=target_version,
            query=query,
            draft_answer=draft_answer,
            is_abstained=is_abstained,
            abstention_code=abstention_code,
            abstention_reason=abstention_reason,
            response_payload=response_payload,
        )
        return FinalizationResult(
            delivered=True,
            replayed=False,
            status="COMMITTED",
            execution_id=execution_id,
            idempotency_key=idempotency_key,
            response_payload=response_payload,
        )
    except Exception as exc:
        logger.error("Durable finalization failed for execution '%s': %s", execution_id, exc)
        if policy == "fail_closed":
            return FinalizationResult(
                delivered=False,
                replayed=False,
                status="DURABILITY_FAILED",
                execution_id=execution_id,
                idempotency_key=idempotency_key,
                response_payload={},
                error=str(exc),
            )
        return FinalizationResult(
            delivered=True,
            replayed=False,
            status="DEGRADED_COMMIT",
            execution_id=execution_id,
            idempotency_key=idempotency_key,
            response_payload=response_payload,
            error=str(exc),
        )
