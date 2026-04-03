import json
import pickle
from pathlib import Path
from typing import List, Dict, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

VECTOR_DB_DIR = Path("vector_db")
INDEX_FILE = VECTOR_DB_DIR / "index.faiss"
METADATA_FILE = VECTOR_DB_DIR / "metadata.pkl"

_model: SentenceTransformer = None
_index: faiss.Index = None
_metadata: List[Dict] = []


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def _load_or_create_index(dim: int = 384) -> faiss.Index:
    global _index
    if _index is not None:
        return _index
    VECTOR_DB_DIR.mkdir(exist_ok=True)
    if INDEX_FILE.exists():
        _index = faiss.read_index(str(INDEX_FILE))
    else:
        _index = faiss.IndexFlatL2(dim)
    return _index


def _load_metadata() -> List[Dict]:
    global _metadata
    if _metadata:
        return _metadata
    if METADATA_FILE.exists():
        with open(METADATA_FILE, "rb") as f:
            _metadata = pickle.load(f)
    return _metadata


def _save():
    VECTOR_DB_DIR.mkdir(exist_ok=True)
    faiss.write_index(_index, str(INDEX_FILE))
    with open(METADATA_FILE, "wb") as f:
        pickle.dump(_metadata, f)


def add_chunks(chunks: List[Dict]):
    """Embed and add chunks to the FAISS index."""
    global _index, _metadata
    if not chunks:
        return

    model = _get_model()
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)

    index = _load_or_create_index(dim=embeddings.shape[1])
    metadata = _load_metadata()

    index.add(embeddings.astype(np.float32))
    metadata.extend(chunks)

    _save()


def search(query: str, k: int = 5) -> List[Dict]:
    """Return top-k most relevant chunks for a query."""
    model = _get_model()
    metadata = _load_metadata()
    index = _load_or_create_index()

    if index.ntotal == 0:
        return []

    query_vec = model.encode([query], convert_to_numpy=True).astype(np.float32)
    k = min(k, index.ntotal)
    distances, indices = index.search(query_vec, k)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx < len(metadata):
            result = dict(metadata[idx])
            result["score"] = float(dist)
            results.append(result)
    return results


def delete_chunks_for_file(filename: str):
    """Remove all chunks belonging to a specific file and rebuild the index."""
    global _index, _metadata
    _load_metadata()
    _load_or_create_index()

    remaining = [m for m in _metadata if m.get("source") != filename]
    if len(remaining) == len(_metadata):
        return  # Nothing to delete

    _metadata = []
    _index = None

    if remaining:
        model = _get_model()
        texts = [c["text"] for c in remaining]
        embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        dim = embeddings.shape[1]
        _index = faiss.IndexFlatL2(dim)
        _index.add(embeddings.astype(np.float32))
        _metadata = remaining
    else:
        _index = faiss.IndexFlatL2(384)
        _metadata = []

    _save()


def list_indexed_files() -> List[str]:
    """Return unique filenames that have been indexed."""
    metadata = _load_metadata()
    return list(dict.fromkeys(m["source"] for m in metadata))


def get_chunk_count() -> int:
    index = _load_or_create_index()
    return index.ntotal
