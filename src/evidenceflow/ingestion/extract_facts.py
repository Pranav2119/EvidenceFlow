"""
extract_facts.py: Source-bound structured fact extraction for PostgreSQL configuration chunks.
Extracts parameter defaults, ranges, and behavior caveats with exact character spans and hashes.
"""

from decimal import Decimal
import re
from typing import Any, Dict, List, Optional

from evidenceflow.graph.nodes.verifier import split_sentences_safely
from evidenceflow.ingestion.manifest import compute_canonical_passage_sha256
from evidenceflow.verification.contracts import ClaimModality, PgVersion, TypedFactRecord
from evidenceflow.verification.typed_facts import (
    SENTINEL_VALUES,
    detect_modality,
    parse_decimal_quantity,
)

VALID_PG_VERSIONS = {"14", "15", "16"}

EXPLICIT_DEFAULT_RE = re.compile(
    r"(?:\b(?:the\s+)?default(?:\s+value|\s+setting)?(?:\s+for\s+this\s+parameter)?\s+(?:is|are)\s+"
    r"(?!used\b|set\b|suitable\b|recommended\b|not\b|ignored\b)"
    r"(?:typically\s+|usually\s+|normally\s+)?((?:[^.;\n]|\.(?=[A-Za-z0-9_]))+)"
    r"|\bdefault\s+setting\s+of\s+(-?\d+(?:\.\d+)?(?:\s*(?:ms|min|kB|MB|GB|TB|bytes|pages|rows|s|h|d|m))?)\b"
    r"|\bdefaults?\s+to\s+((?:[^.;,\n]|\.(?=[A-Za-z0-9_]))+)"
    r"|\b(-?\d+(?:\.\d+)?\s*[a-zA-Z]*)\s*\(which\s+is\s+the\s+default\)"
    r"|If\s+(-?\d+(?:\.\d+)?\s*[a-zA-Z]*)\s+is\s+specified\s*\(which\s+is\s+the\s+default\))",
    re.IGNORECASE,
)


def _extract_parameter_name(chunk: Dict[str, Any]) -> Optional[str]:
    content = chunk.get("content", "")
    m = re.search(r"Parameter:\s*([a-z][a-z0-9_]*)", content, re.IGNORECASE)
    if m:
        return m.group(1).lower()
    title = chunk.get("title", "")
    m_title = re.match(r"^\s*([a-z][a-z0-9_]*)\s*\(", title, re.IGNORECASE)
    if m_title:
        return m_title.group(1).lower()
    return None


def _clean_raw_value(candidate: str) -> str:
    cleaned = candidate.strip().strip(".")
    # Trim trailing conditional clauses after a comma (keep schema lists like '"$user", public')
    cleaned = re.split(
        r",\s+(?:depending|unless|except|if|when|subject|which|but|although|however|typically|usually)\b",
        cleaned,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()
    # Extract parenthesized compact quantity if prose wraps it, e.g. "four megabytes ( 4MB )" -> "4MB"
    m_paren = re.search(r"\(\s*(-?\d+(?:\.\d+)?\s*[a-zA-Z]*)\s*\)", cleaned)
    if m_paren:
        return re.sub(r"\s+", "", m_paren.group(1))
    # Strip trailing parenthetical explanations like "(about 3%)"
    cleaned = re.sub(r"\s*\([^)]*\)\s*$", "", cleaned).strip()
    return cleaned


def _find_sentence_span(content: str, sentence: str, search_from: int = 0) -> tuple[int, int]:
    idx = content.find(sentence, search_from)
    if idx == -1:
        idx = content.find(sentence)
    if idx == -1:
        # Fallback if whitespace collapsed slightly
        words = sentence.split()
        if words:
            idx = content.find(words[0], search_from)
            if idx != -1:
                return idx, min(len(content), idx + len(sentence))
        return 0, len(content)
    return idx, idx + len(sentence)


def extract_facts_from_chunk(
    chunk: Dict[str, Any],
    corpus_revision: str,
    default_review_status: str = "pending",
) -> List[TypedFactRecord]:
    """
    Extracts source-bound TypedFactRecord entries from a configuration chunk.
    Never infers defaults across versions and never extracts from release notes.
    """
    doc_name = str(chunk.get("doc_name") or "")
    cid = str(chunk.get("chunk_id") or chunk.get("id") or "")
    version = str(chunk.get("version") or "")
    content = chunk.get("content", "")

    if not cid or version not in VALID_PG_VERSIONS or not content:
        return []
    if doc_name.startswith("release-") or "-release-" in cid.lower():
        return []

    param_name = _extract_parameter_name(chunk)
    if not param_name:
        return []

    source_hash = compute_canonical_passage_sha256(content)
    pg_ver: PgVersion = version  # type: ignore[assignment]
    records: List[TypedFactRecord] = []
    seen_keys = set()

    sentences = split_sentences_safely(content)
    cursor = 0
    for sentence, _ in sentences:
        span_start, span_end = _find_sentence_span(content, sentence, cursor)
        cursor = max(cursor, span_end)

        # 1. Default extraction
        for m in EXPLICIT_DEFAULT_RE.finditer(sentence):
            raw_cand = next((g for g in m.groups() if g is not None), "")
            raw_val = _clean_raw_value(raw_cand)
            if not raw_val:
                continue

            dec_val, unit, unit_ok = parse_decimal_quantity(raw_val)
            if not unit_ok:
                dec_val, unit = None, None

            modality: ClaimModality = detect_modality(sentence)
            if dec_val is not None and dec_val in SENTINEL_VALUES:
                modality = "sentinel"
            elif modality == "unspecified":
                modality = "fixed"

            cond_text: Optional[str] = None
            if modality in {"typical", "conditional", "sentinel"} or re.search(r"\b(?:if|when|unless|kernel|depends|disables)\b", sentence, re.IGNORECASE):
                cond_text = sentence

            key = ("default", span_start)
            if key not in seen_keys:
                seen_keys.add(key)
                records.append(
                    TypedFactRecord(
                        corpus_revision=corpus_revision,
                        pg_version=pg_ver,
                        parameter_name=param_name,
                        attribute_type="default",
                        raw_value=raw_val,
                        normalized_value=dec_val,
                        unit=unit,
                        modality=modality,
                        condition_text=cond_text,
                        source_chunk_id=cid,
                        source_hash=source_hash,
                        span_start=span_start,
                        span_end=span_end,
                        review_status=default_review_status,  # type: ignore[arg-type]
                    )
                )

        # 2. Restart / reload behavior extraction
        if re.search(
            r"\b(?:only\s+be\s+set\s+at\s+server\s+start|requires?\s+(?:a\s+)?(?:server\s+)?restart|without\s+(?:a\s+)?(?:server\s+)?restart|SIGHUP)\b",
            sentence,
            re.IGNORECASE,
        ):
            behavior_val = (
                "requires_restart"
                if re.search(r"\b(?:only\s+be\s+set\s+at\s+server\s+start|requires?\s+(?:a\s+)?(?:server\s+)?restart)\b", sentence, re.IGNORECASE)
                else "reload_without_restart"
            )
            key = ("behavior", span_start)
            if key not in seen_keys:
                seen_keys.add(key)
                records.append(
                    TypedFactRecord(
                        corpus_revision=corpus_revision,
                        pg_version=pg_ver,
                        parameter_name=param_name,
                        attribute_type="behavior",
                        raw_value=behavior_val,
                        normalized_value=None,
                        unit=None,
                        modality="fixed",
                        condition_text=sentence,
                        source_chunk_id=cid,
                        source_hash=source_hash,
                        span_start=span_start,
                        span_end=span_end,
                        review_status=default_review_status,  # type: ignore[arg-type]
                    )
                )

    return records


def load_facts_from_chunks_jsonl(
    chunks_path: str = "data/processed/chunks.jsonl",
    approve: bool = False,
    persist_postgres: bool = True,
) -> tuple[str, int]:
    """
    Loads chunks from JSONL, builds canonical CorpusManifest, extracts TypedFactRecord rows,
    and optionally persists them to PostgreSQL configuration_facts.
    Returns (corpus_revision, fact_count).
    """
    import json
    from pathlib import Path
    from evidenceflow.ingestion.manifest import build_manifest_from_chunks
    from evidenceflow.storage.fact_repository import PostgresFactRepository

    chunks: List[Dict[str, Any]] = []
    with open(Path(chunks_path), "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                chunks.append(json.loads(line))

    manifest = build_manifest_from_chunks(chunks)
    review_status = "approved" if approve else "pending"
    all_facts: List[TypedFactRecord] = []
    for chunk in chunks:
        all_facts.extend(
            extract_facts_from_chunk(
                chunk,
                corpus_revision=manifest.corpus_revision,
                default_review_status=review_status,
            )
        )

    if persist_postgres:
        PostgresFactRepository().upsert_facts(all_facts)
    return manifest.corpus_revision, len(all_facts)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract and load PostgreSQL configuration facts.")
    parser.add_argument("--chunks", type=str, default="data/processed/chunks.jsonl")
    parser.add_argument("--approve", action="store_true", help="Mark extracted facts as approved")
    parser.add_argument("--dry-run", action="store_true", help="Skip PostgreSQL upsert")
    args = parser.parse_args()
    rev, count = load_facts_from_chunks_jsonl(
        chunks_path=args.chunks,
        approve=args.approve,
        persist_postgres=not args.dry_run,
    )
    print(f"Corpus revision: {rev} | Extracted facts: {count} (approved={args.approve}, dry_run={args.dry_run})")
