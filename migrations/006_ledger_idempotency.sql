-- 006_ledger_idempotency.sql: Durable execution idempotency and monotonic thread step uniqueness.

CREATE TABLE IF NOT EXISTS execution_deliveries (
    idempotency_key VARCHAR(128) PRIMARY KEY,
    execution_id VARCHAR(128) NOT NULL,
    thread_id VARCHAR(128) NOT NULL,
    turn_id UUID NOT NULL,
    status VARCHAR(32) NOT NULL,
    response_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_execution_deliveries_thread
    ON execution_deliveries (thread_id, created_at);

CREATE UNIQUE INDEX IF NOT EXISTS ux_ledger_thread_step
    ON step_ledger (thread_id, step_number);

DO $$
BEGIN
    IF EXISTS (SELECT FROM pg_catalog.pg_roles WHERE rolname = 'evidenceflow_app') THEN
        GRANT SELECT, INSERT ON execution_deliveries TO evidenceflow_app;
        REVOKE UPDATE, DELETE, TRUNCATE ON execution_deliveries FROM evidenceflow_app;
    END IF;
END
$$;
