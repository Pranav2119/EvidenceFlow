"""
fact_repository.py: Parameterized, corpus-revision and version-scoped repository
for reviewed TypedFactRecord entries.
"""

from decimal import Decimal
import logging
from typing import Dict, List, Optional, Protocol, Sequence

from evidenceflow.verification.contracts import PgVersion, TypedFactRecord

logger = logging.getLogger(__name__)


class FactRepository(Protocol):
    def get_approved_facts(
        self,
        corpus_revision: str,
        pg_version: PgVersion,
        parameter_name: str,
        attribute_type: str,
    ) -> List[TypedFactRecord]:
        ...


class InMemoryFactRepository:
    """In-memory repository for unit testing and offline structured fact routing."""

    def __init__(self, facts: Optional[Sequence[TypedFactRecord]] = None):
        self._facts: List[TypedFactRecord] = list(facts or [])

    def upsert_facts(self, facts: Sequence[TypedFactRecord]) -> None:
        existing_keys = {
            (
                f.corpus_revision,
                f.pg_version,
                f.parameter_name,
                f.attribute_type,
                f.source_chunk_id,
                f.span_start,
            ): i
            for i, f in enumerate(self._facts)
        }
        for fact in facts:
            k = (
                fact.corpus_revision,
                fact.pg_version,
                fact.parameter_name,
                fact.attribute_type,
                fact.source_chunk_id,
                fact.span_start,
            )
            if k in existing_keys:
                self._facts[existing_keys[k]] = fact
            else:
                existing_keys[k] = len(self._facts)
                self._facts.append(fact)

    def get_approved_facts(
        self,
        corpus_revision: str,
        pg_version: PgVersion,
        parameter_name: str,
        attribute_type: str,
    ) -> List[TypedFactRecord]:
        param = parameter_name.strip().lower()
        return [
            f
            for f in self._facts
            if f.corpus_revision == corpus_revision
            and f.pg_version == pg_version
            and f.parameter_name.lower() == param
            and f.attribute_type == attribute_type
            and f.review_status == "approved"
        ]


class PostgresFactRepository:
    """PostgreSQL implementation of FactRepository using parameterized psycopg queries."""

    def __init__(self, connection_pool=None):
        self._pool = connection_pool

    def _get_pool(self):
        if self._pool is None:
            from evidenceflow.storage.ledger import get_connection_pool
            self._pool = get_connection_pool(use_app_role=True)
        return self._pool

    def upsert_facts(self, facts: Sequence[TypedFactRecord]) -> int:
        """Upserts extracted TypedFactRecord rows using owner credentials."""
        if not facts:
            return 0
        import psycopg
        from evidenceflow.storage.ledger import get_postgres_connection_string

        conn_str = get_postgres_connection_string(use_app_role=False)
        inserted = 0
        with psycopg.connect(conn_str, autocommit=True) as conn:
            with conn.cursor() as cur:
                for fact in facts:
                    cur.execute(
                        """
                        INSERT INTO configuration_facts (
                            corpus_revision, pg_version, parameter_name, attribute_type,
                            raw_value, normalized_value, unit, modality, condition_text,
                            source_chunk_id, source_hash, span_start, span_end, review_status
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (corpus_revision, pg_version, parameter_name, attribute_type, source_chunk_id, span_start)
                        DO UPDATE SET
                            raw_value = EXCLUDED.raw_value,
                            normalized_value = EXCLUDED.normalized_value,
                            unit = EXCLUDED.unit,
                            modality = EXCLUDED.modality,
                            condition_text = EXCLUDED.condition_text,
                            source_hash = EXCLUDED.source_hash,
                            span_end = EXCLUDED.span_end,
                            review_status = EXCLUDED.review_status;
                        """,
                        (
                            fact.corpus_revision,
                            fact.pg_version,
                            fact.parameter_name.strip().lower(),
                            fact.attribute_type,
                            fact.raw_value,
                            fact.normalized_value,
                            fact.unit,
                            fact.modality,
                            fact.condition_text,
                            fact.source_chunk_id,
                            fact.source_hash,
                            fact.span_start,
                            fact.span_end,
                            fact.review_status,
                        ),
                    )
                    inserted += 1
        return inserted

    def get_approved_facts(
        self,
        corpus_revision: str,
        pg_version: PgVersion,
        parameter_name: str,
        attribute_type: str,
    ) -> List[TypedFactRecord]:
        pool = self._get_pool()
        with pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT corpus_revision, pg_version, parameter_name, attribute_type,
                           raw_value, normalized_value, unit, modality, condition_text,
                           source_chunk_id, source_hash, span_start, span_end, review_status
                    FROM configuration_facts
                    WHERE corpus_revision = %s
                      AND pg_version = %s
                      AND parameter_name = %s
                      AND attribute_type = %s
                      AND review_status = 'approved'
                    ORDER BY span_start ASC;
                    """,
                    (corpus_revision, pg_version, parameter_name.strip().lower(), attribute_type),
                )
                rows = cur.fetchall()

        results: List[TypedFactRecord] = []
        for row in rows:
            data: Dict[str, object] = dict(row) if isinstance(row, dict) else {
                "corpus_revision": row[0],
                "pg_version": row[1],
                "parameter_name": row[2],
                "attribute_type": row[3],
                "raw_value": row[4],
                "normalized_value": row[5],
                "unit": row[6],
                "modality": row[7],
                "condition_text": row[8],
                "source_chunk_id": row[9],
                "source_hash": row[10],
                "span_start": row[11],
                "span_end": row[12],
                "review_status": row[13],
            }
            if data.get("normalized_value") is not None and not isinstance(data["normalized_value"], Decimal):
                data["normalized_value"] = Decimal(str(data["normalized_value"]))
            results.append(TypedFactRecord(**data))  # type: ignore[arg-type]
        return results
