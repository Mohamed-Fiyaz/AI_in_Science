"""Semantic (embedding-space) metrics. See docs/metrics.md §3.

All functions take L2-normalised embedding matrices (one row per text), so
cosine similarity is a dot product.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache

import numpy as np

#: Fixed for the whole study; changing it invalidates every semantic result.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=2)
def get_model(name: str = EMBEDDING_MODEL):
    import torch
    from sentence_transformers import SentenceTransformer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return SentenceTransformer(name, device=device)


def embed(texts: Sequence[str], model_name: str = EMBEDDING_MODEL) -> np.ndarray:
    """Embed texts into unit-length vectors."""
    return get_model(model_name).encode(
        list(texts), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    )


def chunk_words(text: str, max_words: int = 200) -> list[str]:
    """Split a long text into consecutive chunks of at most ``max_words`` words.

    Paragraph breaks (blank lines) are respected where possible; a paragraph longer
    than ``max_words`` is cut into equal word windows.
    """
    chunks: list[str] = []
    current: list[str] = []
    for para in (p.split() for p in text.split("\n\n")):
        while len(para) > max_words:  # long paragraph: flush, then cut it
            if current:
                chunks.append(" ".join(current))
                current = []
            chunks.append(" ".join(para[:max_words]))
            para = para[max_words:]
        if len(current) + len(para) > max_words and current:
            chunks.append(" ".join(current))
            current = []
        current += para
    if current:
        chunks.append(" ".join(current))
    return chunks


def embed_long(
    texts: Sequence[str],
    max_words: int = 200,
    embed_fn: Callable[[list[str]], np.ndarray] | None = None,
) -> np.ndarray:
    """Unit-length embeddings for texts longer than the model's input window.

    MiniLM reads at most 256 word pieces, so a full paper would be cut after its
    first paragraph. Each text is split with :func:`chunk_words`, every chunk is
    embedded, and the chunk vectors are averaged (weighted by chunk length) and
    re-normalised. ``embed_fn`` defaults to :func:`embed` (replaceable in tests).
    """
    embed_fn = embed_fn or embed
    per_text = [chunk_words(t, max_words) or [""] for t in texts]
    flat = [c for chunks in per_text for c in chunks]
    vectors = embed_fn(flat)
    out, i = [], 0
    for chunks in per_text:
        w = np.array([max(len(c.split()), 1) for c in chunks], dtype=float)
        v = (vectors[i : i + len(chunks)] * w[:, None]).sum(axis=0)
        out.append(v / np.linalg.norm(v))
        i += len(chunks)
    return np.vstack(out)


def rowwise_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between row i of ``a`` and row i of ``b`` (content preservation)."""
    return np.einsum("ij,ij->i", a, b)


def dispersion(emb: np.ndarray) -> float:
    """Mean pairwise cosine distance within a group. Lower over time = convergence."""
    n = len(emb)
    if n < 2:
        return float("nan")
    sims = emb @ emb.T
    mean_off_diag = (sims.sum() - np.trace(sims)) / (n * (n - 1))
    return float(1.0 - mean_off_diag)


def centroid(emb: np.ndarray) -> np.ndarray:
    c = emb.mean(axis=0)
    return c / np.linalg.norm(c)


def centroid_distance(emb: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Cosine distance of each row of ``emb`` to the centroid of ``reference``."""
    return 1.0 - emb @ centroid(reference)


def ai_direction_projection(emb: np.ndarray, human: np.ndarray, ai: np.ndarray) -> np.ndarray:
    """Projection of each row onto the unit vector from the human to the AI centroid.

    Learn ``human``/``ai`` on the controlled benchmark only, then apply the
    projection to the longitudinal corpus.
    """
    direction = ai.mean(axis=0) - human.mean(axis=0)
    direction /= np.linalg.norm(direction)
    return (emb - human.mean(axis=0)) @ direction
