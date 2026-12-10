"""Semantic (embedding-space) metrics. See docs/metrics.md §3.

All functions take L2-normalised embedding matrices (one row per text), so
cosine similarity is a dot product.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from functools import lru_cache

import numpy as np
import pandas as pd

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


#: Larger embedding model for the full study (0.6B parameters, 1,024 dimensions,
#: reads up to 32k tokens, so a whole introduction fits in one pass). MiniLM stays
#: the pilot model and a robustness check: a result should hold under both.
LARGE_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


def split_sentences(text: str, min_words: int = 3) -> list[str]:
    """Sentences of a text (regex split; fragments under ``min_words`` words are dropped)."""
    return [s for s in _SENT_SPLIT.split(text.strip()) if len(s.split()) >= min_words]


# ------------------------------------------------------------ per text (needs sentence vectors)


def local_coherence(sent_emb: np.ndarray) -> tuple[float, float]:
    """Mean and std of the cosine similarity between consecutive sentences.

    LLM text is expected to move more smoothly from sentence to sentence (higher
    mean) and more evenly (lower std) than human text, which jumps more.
    """
    if len(sent_emb) < 2:
        return float("nan"), float("nan")
    sims = np.einsum("ij,ij->i", sent_emb[:-1], sent_emb[1:])
    return float(sims.mean()), float(sims.std())


def semantic_spread(sent_emb: np.ndarray) -> float:
    """Mean cosine distance of a text's sentences to the text's own centroid.

    How much ground one text covers. Lower = the sentences restate one idea.
    """
    if len(sent_emb) < 2:
        return float("nan")
    return float(np.mean(1.0 - sent_emb @ centroid(sent_emb)))


def sentence_features(
    texts: Sequence[str], embed_fn: Callable[[list[str]], np.ndarray] | None = None
) -> pd.DataFrame:
    """Per-text semantic features from sentence embeddings, one row per text."""
    embed_fn = embed_fn or embed
    per_text = [split_sentences(t) for t in texts]
    flat = [s for sents in per_text for s in sents]
    vectors = embed_fn(flat) if flat else np.zeros((0, 1))
    rows, i = [], 0
    for sents in per_text:
        v = vectors[i : i + len(sents)]
        i += len(sents)
        coh, coh_std = local_coherence(v)
        rows.append({"coherence": coh, "coherence_std": coh_std, "spread": semantic_spread(v)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- per group


def vendi_score(emb: np.ndarray) -> float:
    """Vendi score (Friedman & Dieng 2023): the effective number of distinct texts.

    exp of the Shannon entropy of the eigenvalues of the similarity matrix / n.
    Equals n for n unrelated texts and 1 for n identical ones. Unlike mean pairwise
    distance it notices clusters (many near-duplicates of a few templates).
    Compare groups of equal size, or report vendi_score / n.
    """
    n = len(emb)
    if n == 0:
        return float("nan")
    eig = np.linalg.eigvalsh(emb @ emb.T / n)
    eig = eig[eig > 1e-12]
    return float(np.exp(-(eig * np.log(eig)).sum()))


def knn_similarity(emb: np.ndarray, k: int = 5) -> np.ndarray:
    """Per text: mean cosine similarity to its ``k`` nearest other texts in the group.

    Typicality. If texts converge (homogenisation), every text gets closer to its
    neighbours even when the group's centre does not move.
    """
    n = len(emb)
    if n < 2:
        return np.full(n, np.nan)
    sims = emb @ emb.T
    np.fill_diagonal(sims, -np.inf)
    k = min(k, n - 1)
    return np.sort(sims, axis=1)[:, -k:].mean(axis=1)
