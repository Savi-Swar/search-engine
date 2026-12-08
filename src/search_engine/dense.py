"""Dense retrieval: an open bi-encoder in front of our HNSW index."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from search_engine import Hnsw

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
}


class Encoder:
    def __init__(
        self, model: str = DEFAULT_MODEL, max_seq_length: int = 256, device: str | None = None
    ) -> None:
        """``device``: a torch device name; by default the Apple GPU when there
        is one, else the CPU."""
        import torch
        from sentence_transformers import SentenceTransformer

        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        self.model_name = model
        self.model = SentenceTransformer(model, device=device)
        self.model.max_seq_length = max_seq_length

    def encode(
        self, texts: Sequence[str], batch_size: int = 128, query: bool = False
    ) -> np.ndarray:
        prefix = QUERY_PREFIX.get(self.model_name, "") if query else ""
        emb = self.model.encode(
            [prefix + t for t in texts],
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 5000,
        )
        return np.ascontiguousarray(emb, dtype=np.float32)


def encode_corpus_cached(enc: Encoder, docs: dict[str, str], cache: Path) -> np.ndarray:
    """Encode once, cache as .npy next to an id list."""
    if cache.exists():
        return np.load(cache)
    emb = enc.encode(list(docs.values()))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, emb)
    return emb


class DenseIndex:
    def __init__(self, ids: list[str], emb: np.ndarray, m: int = 16, ef_construction: int = 200):
        self.ids = ids
        self.hnsw = Hnsw(emb, m=m, ef_construction=ef_construction, metric="cosine")

    def search_batch(
        self, q: np.ndarray, k: int = 100, ef: int = 256
    ) -> list[list[tuple[str, float]]]:
        ids, dists = self.hnsw.search_batch(q, k=k, ef=ef)
        out: list[list[tuple[str, float]]] = []
        for r in range(len(q)):
            row = []
            for j in range(k):
                i = ids[r * k + j]
                if i == 2**32 - 1:
                    continue
                row.append((self.ids[i], 1.0 - dists[r * k + j]))
            out.append(row)
        return out
