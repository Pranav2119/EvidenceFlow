"""
index_qdrant.py: Batch embedding and indexing of documentation chunks into Qdrant.
"""

import argparse
import hashlib
import json
import logging
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from qdrant_client.http import models
from evidenceflow.config import get_settings
from evidenceflow.storage import get_qdrant_client
from evidenceflow.storage.embeddings import get_embeddings, get_sparse_embeddings, get_vector_dimension
from evidenceflow.storage.init_qdrant import init_collection

logger = logging.getLogger(__name__)


def generate_qdrant_uuid(chunk_id: str) -> str:
    """
    Qdrant string IDs must be RFC 4122 UUIDs.
    Deterministically converts human-readable chunk_id into a stable UUIDv5.
    D2-6: Uses a project-specific namespace (not NAMESPACE_DNS) to avoid semantic
    mismatch and prevent collision with unrelated systems using the same namespace.
    """
    # Fixed project namespace UUID — never change this or all existing point IDs will shift
    EVIDENCEFLOW_NS = uuid.UUID("6ba7b814-9dad-11d1-80b4-00c04fd430c8")
    return str(uuid.uuid5(EVIDENCEFLOW_NS, chunk_id))


def _load_chunks(input_file: Path) -> tuple[List[Dict[str, Any]], str]:
    """Loads chunks from JSONL and returns (chunks, file_sha256)."""
    raw_bytes = input_file.read_bytes()
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    chunks: List[Dict[str, Any]] = []
    for line in raw_bytes.decode("utf-8").splitlines():
        line = line.strip()
        if line:
            chunks.append(json.loads(line))
    return chunks, file_sha256


def _build_point_struct(
    chunk: Dict[str, Any],
    vector: List[float],
    sparse_vector: Optional[Tuple[List[int], List[float]]] = None,
) -> models.PointStruct:
    """Builds a Qdrant PointStruct from a chunk record with named dense + optional sparse vectors."""
    point_id = generate_qdrant_uuid(chunk["id"])
    doc_name = chunk["doc_name"]
    doc_type = (
        "release_notes"
        if str(doc_name).startswith("release-") or "-release-" in str(chunk["id"])
        else "configuration"
    )
    payload = {
        "chunk_id": chunk["id"],
        "version": chunk["version"],
        "doc_name": doc_name,
        "doc_type": doc_type,
        "section": chunk.get("section", ""),
        "title": chunk.get("title", ""),
        "content": chunk["content"],
        "sha256": chunk["sha256"],
        "char_count": chunk.get("char_count", len(chunk["content"])),
    }
    vec_payload: Dict[str, Any] = {"dense": vector}
    if sparse_vector is not None:
        indices, values = sparse_vector
        vec_payload["sparse"] = models.SparseVector(indices=indices, values=values)
    return models.PointStruct(id=point_id, vector=vec_payload, payload=payload)


def export_precomputed_embeddings(
    input_file: Path = Path("data/processed/chunks.jsonl"),
    output_file: Path = Path("data/processed/chunks_fastembed_vectors.npz"),
    batch_size: int = 32,
) -> Path:
    """Computes dense + sparse embeddings for chunks.jsonl and exports a verified .npz bundle."""
    settings = get_settings()
    chunks, file_sha256 = _load_chunks(input_file)
    dim = get_vector_dimension()
    all_vectors: List[List[float]] = []
    sparse_indptr: List[int] = [0]
    sparse_indices: List[int] = []
    sparse_values: List[float] = []

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        texts = [c["content"] for c in batch]
        all_vectors.extend(get_embeddings(texts))
        for idx_list, val_list in get_sparse_embeddings(texts):
            sparse_indices.extend(idx_list)
            sparse_values.extend(val_list)
            sparse_indptr.append(len(sparse_indices))

    output_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_file,
        chunks_sha256=np.array(file_sha256),
        embedding_provider=np.array(settings.EMBEDDING_PROVIDER),
        model_name=np.array("BAAI/bge-small-en-v1.5" if settings.EMBEDDING_PROVIDER == "fastembed" else settings.GEMINI_EMBEDDING_MODEL),
        sparse_model=np.array(settings.SPARSE_EMBEDDING_MODEL),
        vector_dim=np.array(dim, dtype=np.int32),
        chunk_ids=np.array([c["id"] for c in chunks]),
        chunk_sha256s=np.array([c["sha256"] for c in chunks]),
        vectors=np.asarray(all_vectors, dtype=np.float32),
        sparse_indptr=np.asarray(sparse_indptr, dtype=np.int32),
        sparse_indices=np.asarray(sparse_indices, dtype=np.int64),
        sparse_values=np.asarray(sparse_values, dtype=np.float32),
    )
    logger.info(
        "Exported %d pre-computed %d-dim dense + %s sparse vectors to %s (chunks_sha256=%s)",
        len(chunks),
        dim,
        settings.SPARSE_EMBEDDING_MODEL,
        output_file,
        file_sha256[:12],
    )
    return output_file


def index_from_precomputed(
    input_file: Path = Path("data/processed/chunks.jsonl"),
    vectors_file: Path = Path("data/processed/chunks_fastembed_vectors.npz"),
    batch_size: int = 256,
    recreate: bool = False,
) -> Optional[int]:
    """
    Uploads pre-computed dense + sparse embeddings into Qdrant when the .npz bundle exists and
    matches chunks.jsonl SHA-256, chunk IDs, chunk hashes, provider, dimension, and sparse model.
    Returns uploaded point count, or None if missing/mismatched so caller can fall back.
    """
    if not vectors_file.exists() or not input_file.exists():
        return None

    settings = get_settings()
    if settings.EMBEDDING_PROVIDER != "fastembed":
        logger.info("Pre-computed fastembed bundle skipped (EMBEDDING_PROVIDER=%s).", settings.EMBEDDING_PROVIDER)
        return None

    chunks, file_sha256 = _load_chunks(input_file)
    expected_dim = get_vector_dimension()

    try:
        with np.load(vectors_file, allow_pickle=False) as bundle:
            bundle_sha = str(bundle["chunks_sha256"].item())
            bundle_provider = str(bundle["embedding_provider"].item())
            bundle_dim = int(bundle["vector_dim"].item())
            bundle_ids = bundle["chunk_ids"].tolist()
            bundle_hashes = bundle["chunk_sha256s"].tolist()
            vectors = bundle["vectors"]
            if "sparse_indptr" not in bundle or "sparse_indices" not in bundle or "sparse_values" not in bundle:
                logger.warning("Pre-computed bundle '%s' lacks sparse vectors; falling back to live indexing.", vectors_file)
                return None
            bundle_sparse_model = str(bundle["sparse_model"].item()) if "sparse_model" in bundle else ""
            sparse_indptr = bundle["sparse_indptr"]
            sparse_indices = bundle["sparse_indices"]
            sparse_values = bundle["sparse_values"]
    except Exception as exc:
        logger.warning("Failed to read pre-computed embeddings '%s' (%s); falling back to live embedding.", vectors_file, exc)
        return None

    if bundle_sparse_model and bundle_sparse_model != settings.SPARSE_EMBEDDING_MODEL:
        logger.warning(
            "Pre-computed sparse model mismatch (%s != %s); falling back to live embedding.",
            bundle_sparse_model,
            settings.SPARSE_EMBEDDING_MODEL,
        )
        return None

    if bundle_sha != file_sha256 or bundle_provider != settings.EMBEDDING_PROVIDER or bundle_dim != expected_dim:
        logger.warning(
            "Pre-computed embeddings mismatch (sha/provider/dim); falling back to live embedding."
        )
        return None

    if vectors.shape != (len(chunks), expected_dim) or len(sparse_indptr) != len(chunks) + 1:
        logger.warning("Pre-computed vector shape %s != (%d, %d); falling back.", vectors.shape, len(chunks), expected_dim)
        return None

    if bundle_ids != [c["id"] for c in chunks] or bundle_hashes != [c["sha256"] for c in chunks]:
        logger.warning("Pre-computed chunk IDs/hashes do not match chunks.jsonl; falling back to live embedding.")
        return None

    collection_name = init_collection(recreate=recreate)
    client = get_qdrant_client()
    total = len(chunks)
    uploaded = 0
    logger.info("Uploading %d verified pre-computed hybrid embeddings from %s to '%s'...", total, vectors_file, collection_name)
    for i in range(0, total, batch_size):
        batch_chunks = chunks[i : i + batch_size]
        batch_vecs = vectors[i : i + batch_size].tolist()
        points = []
        for offset, (c, v) in enumerate(zip(batch_chunks, batch_vecs)):
            g_idx = i + offset
            s_start = int(sparse_indptr[g_idx])
            s_end = int(sparse_indptr[g_idx + 1])
            s_vec = (sparse_indices[s_start:s_end].tolist(), sparse_values[s_start:s_end].tolist())
            points.append(_build_point_struct(c, v, sparse_vector=s_vec))
        client.upsert(collection_name=collection_name, points=points)
        uploaded += len(points)
        logger.info("  Uploaded %d / %d pre-computed points (%.1f%%)", uploaded, total, (uploaded / total) * 100)

    info = client.get_collection(collection_name)
    logger.info("Pre-computed indexing complete! Qdrant reports %d points in '%s'", info.points_count, collection_name)
    return info.points_count


def index_chunks(
    input_file: Path = Path("data/processed/chunks.jsonl"),
    batch_size: int = 64,
    recreate: bool = False,
) -> int:
    """
    Reads chunks from JSONL, generates dense + sparse embeddings in batches, and upserts into Qdrant.
    """
    collection_name = init_collection(recreate=recreate)

    # D2-5: use shared factory
    client = get_qdrant_client()

    logger.info("Reading chunks from %s ...", input_file)
    chunks, _ = _load_chunks(input_file)

    total = len(chunks)
    logger.info("Loaded %d chunks. Generating hybrid embeddings and uploading to '%s' (batch_size=%d)...", total, collection_name, batch_size)

    uploaded = 0
    for i in range(0, total, batch_size):
        batch = chunks[i : i + batch_size]
        batch_texts = [c["content"] for c in batch]

        # Generate dense + sparse embeddings for the batch
        embeddings = get_embeddings(batch_texts)
        sparse_embeddings = get_sparse_embeddings(batch_texts)

        # Build Qdrant PointStruct list
        points = [
            _build_point_struct(chunk, vector, sparse_vector=sp_vec)
            for chunk, vector, sp_vec in zip(batch, embeddings, sparse_embeddings)
        ]

        client.upsert(collection_name=collection_name, points=points)
        uploaded += len(points)
        logger.info("  Uploaded %d / %d chunks (%.1f%%)", uploaded, total, (uploaded / total) * 100)

    # Verify final count in collection
    info = client.get_collection(collection_name)
    logger.info("\nIndexing complete! Qdrant reports %d points in '%s'", info.points_count, collection_name)
    return info.points_count


def main():
    parser = argparse.ArgumentParser(description="Index documentation chunks into Qdrant.")
    parser.add_argument("--input", type=Path, default=Path("data/processed/chunks.jsonl"), help="Path to chunks.jsonl")
    parser.add_argument("--batch-size", type=int, default=64, help="Embedding batch size (default: 64)")
    parser.add_argument("--recreate", action="store_true", help="Recreate collection before indexing")
    parser.add_argument("--export-vectors", type=Path, default=None, help="Export verified pre-computed .npz vectors instead of indexing")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.export_vectors is not None:
        export_precomputed_embeddings(input_file=args.input, output_file=args.export_vectors)
    else:
        index_chunks(input_file=args.input, batch_size=args.batch_size, recreate=args.recreate)


if __name__ == "__main__":
    main()
