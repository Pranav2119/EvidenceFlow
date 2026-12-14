#!/bin/sh
set -eu

BACKUP_DIR="${BACKUP_DIR:-/backups}"
RETENTION_DAYS="${BACKUP_RETENTION_DAYS:-7}"
INTERVAL_SECONDS="${BACKUP_INTERVAL_SECONDS:-86400}"

mkdir -p "$BACKUP_DIR/postgres" "$BACKUP_DIR/neo4j"

run_backup() {
    stamp="$(date -u +%Y-%m-%d_%H%M%S)"
    pg_file="$BACKUP_DIR/postgres/postgres_${POSTGRES_DB}_${stamp}.sql.gz"
    neo_file="$BACKUP_DIR/neo4j/neo4j_data_${stamp}.tar.gz"

    echo "[$(date -u +%FT%TZ)] Starting PostgreSQL backup -> $pg_file"
    PGPASSWORD="$POSTGRES_PASSWORD" pg_dump \
        -h "${POSTGRES_HOST:-postgres}" \
        -p "${POSTGRES_PORT:-5432}" \
        -U "$POSTGRES_USER" \
        -d "$POSTGRES_DB" \
        --no-owner --no-privileges \
        | gzip -c > "${pg_file}.tmp"
    mv "${pg_file}.tmp" "$pg_file"

    echo "[$(date -u +%FT%TZ)] Starting Neo4j data archive -> $neo_file"
    tar -czf "${neo_file}.tmp" -C /neo4j_data .
    mv "${neo_file}.tmp" "$neo_file"

    find "$BACKUP_DIR/postgres" -type f -name '*.sql.gz' -mtime "+$RETENTION_DAYS" -delete
    find "$BACKUP_DIR/neo4j" -type f -name '*.tar.gz' -mtime "+$RETENTION_DAYS" -delete
    echo "[$(date -u +%FT%TZ)] Backup complete (pg=$(wc -c < "$pg_file")B, neo4j=$(wc -c < "$neo_file")B)"
}

if [ "${1:-}" = "--once" ]; then
    run_backup
    exit 0
fi

while true; do
    run_backup || echo "[$(date -u +%FT%TZ)] WARNING: backup cycle failed" >&2
    sleep "$INTERVAL_SECONDS"
done
