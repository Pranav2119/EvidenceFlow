-- 005_configuration_facts.sql: Source-bound structured PostgreSQL parameter facts.

CREATE TABLE IF NOT EXISTS configuration_facts (
    id BIGSERIAL PRIMARY KEY,
    corpus_revision TEXT NOT NULL,
    pg_version TEXT NOT NULL CHECK (pg_version IN ('14', '15', '16')),
    parameter_name TEXT NOT NULL,
    attribute_type TEXT NOT NULL,
    raw_value TEXT NOT NULL,
    normalized_value NUMERIC,
    unit TEXT,
    modality TEXT NOT NULL,
    condition_text TEXT,
    source_chunk_id TEXT NOT NULL,
    source_hash TEXT NOT NULL,
    span_start INTEGER NOT NULL CHECK (span_start >= 0),
    span_end INTEGER NOT NULL CHECK (span_end > span_start),
    review_status TEXT NOT NULL DEFAULT 'pending' CHECK (review_status IN ('pending', 'approved', 'rejected')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (corpus_revision, pg_version, parameter_name, attribute_type, source_chunk_id, span_start)
);

CREATE INDEX IF NOT EXISTS idx_fact_lookup
    ON configuration_facts (corpus_revision, pg_version, parameter_name, attribute_type);

DO $$
BEGIN
    IF EXISTS (SELECT FROM pg_catalog.pg_roles WHERE rolname = 'evidenceflow_app') THEN
        GRANT SELECT, INSERT ON configuration_facts TO evidenceflow_app;
        GRANT USAGE, SELECT ON SEQUENCE configuration_facts_id_seq TO evidenceflow_app;
    END IF;
END
$$;
