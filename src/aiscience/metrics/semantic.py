"""Semantic (embedding-space) metrics. See docs/metrics.md §3.

All functions take L2-normalised embedding matrices (one row per text), so
cosine similarity is a dot product.
"""

from __future__ import annotations

from collections.abc import Sequence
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
