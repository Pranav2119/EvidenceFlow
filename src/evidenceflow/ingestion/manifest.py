"""
manifest.py: Canonical corpus passage hashing, immutable manifest generation,
and content-recomputation integrity verification.
"""

from datetime import datetime, timezone
import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple
import unicodedata
from pydantic import BaseModel, Field


def compute_canonical_passage_sha256(content: str) -> str:
    """Computes canonical NFC-normalized UTF-8 SHA-256 hex digest for passage content."""
    normalized = unicodedata.normalize("NFC", content)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class PassageManifestEntry(BaseModel):
    chunk_id: str
    pg_version: str
    doc_name: str
    doc_type: str
    sha256: str
    byte_length: int


class CorpusManifest(BaseModel):
    corpus_revision: str
    generated_at: str
    chunk_count: int
    manifest_sha256: str
    entries: Dict[str, PassageManifestEntry] = Field(default_factory=dict)


def build_manifest_from_chunks(
    chunks: Sequence[Dict[str, Any]],
    corpus_revision: Optional[str] = None,
) -> CorpusManifest:
    """Builds an immutable CorpusManifest by recomputing SHA-256 directly from chunk content."""
    entries: Dict[str, PassageManifestEntry] = {}
    canonical_pairs: List[Tuple[str, str]] = []

    for chunk in chunks:
        cid = chunk.get("chunk_id") or chunk.get("id")
        content = chunk.get("content", "")
        if not cid or not isinstance(content, str):
            continue
        doc_name = str(chunk.get("doc_name") or "")
        doc_type = str(
            chunk.get("doc_type")
            or ("release_notes" if doc_name.startswith("release-") or "-release-" in str(cid) else "configuration")
        )
        digest = compute_canonical_passage_sha256(content)
        entries[cid] = PassageManifestEntry(
            chunk_id=cid,
            pg_version=str(chunk.get("version") or ""),
            doc_name=doc_name,
            doc_type=doc_type,
            sha256=digest,
            byte_length=len(content.encode("utf-8")),
        )
        canonical_pairs.append((cid, digest))

    canonical_pairs.sort(key=lambda item: item[0])
    manifest_payload = json.dumps(canonical_pairs, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    manifest_sha = hashlib.sha256(manifest_payload).hexdigest()
    revision = corpus_revision or f"rev-{manifest_sha[:12]}"

    return CorpusManifest(
        corpus_revision=revision,
        generated_at=datetime.now(timezone.utc).isoformat(),
        chunk_count=len(entries),
        manifest_sha256=manifest_sha,
        entries=entries,
    )


def verify_passage_integrity(
    passage: Dict[str, Any],
    manifest: Optional[CorpusManifest] = None,
) -> Tuple[bool, Optional[str]]:
    """
    Recomputes canonical content SHA-256 and validates against stored metadata and manifest.
    Catches silent text mutation even when stored sha256 metadata was left unchanged.
    """
    cid = passage.get("chunk_id") or passage.get("id")
    content = passage.get("content")
    if not cid or not isinstance(content, str):
        return False, "INVALID_PASSAGE_RECORD"

    recomputed = compute_canonical_passage_sha256(content)
    stored_hash = passage.get("sha256") or passage.get("chunk_hash")
    if stored_hash and stored_hash != recomputed:
        return False, f"CONTENT_METADATA_MISMATCH:{cid}"

    if manifest is not None:
        entry = manifest.entries.get(cid)
        if entry is None:
            return False, f"PASSAGE_NOT_IN_MANIFEST:{cid}"
        if entry.sha256 != recomputed:
            return False, f"MANIFEST_HASH_MISMATCH:{cid}"

    return True, None


def verify_manifest_consistency(
    chunks: Sequence[Dict[str, Any]],
    manifest: CorpusManifest,
) -> List[str]:
    """Returns a list of integrity violations between chunks and manifest."""
    errors: List[str] = []
    seen_ids = set()
    for chunk in chunks:
        cid = chunk.get("chunk_id") or chunk.get("id")
        if not cid:
            errors.append("MISSING_CHUNK_ID")
            continue
        seen_ids.add(cid)
        ok, err = verify_passage_integrity(chunk, manifest=manifest)
        if not ok and err:
            errors.append(err)

    for expected_id in sorted(set(manifest.entries.keys()) - seen_ids):
        errors.append(f"MISSING_FROM_CORPUS:{expected_id}")

    return errors
