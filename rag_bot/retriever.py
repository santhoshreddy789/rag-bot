"""Rank embedded chunks by cosine similarity to a question embedding.

The question and every chunk are embedded with the same model (see
``rag_bot.embedder``). This module then scores each chunk with exact
cosine similarity — how closely the two vectors point in the same
direction — in memory, with NumPy. Nothing is stored and no chunk is
filtered out by a threshold; the best matches are simply returned
first.

NumPy is imported lazily, only when a search runs, so importing this
module and the ``chunk`` command need nothing extra installed. Install
NumPy (with the embedding model) only for ``embed``, ``search``, and
``eval`` with::

    python -m pip install -e ".[embeddings]"
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from types import ModuleType

from rag_bot.chunker import Chunk
from rag_bot.embedder import (
    EmbeddedChunk,
    EmbeddingError,
    TextEmbedder,
    embed_chunks,
)


class RetrievalError(RuntimeError):
    """Raised when chunks cannot be ranked for a question."""


@dataclass(frozen=True)
class SearchResult:
    """One chunk with its cosine score against the question, best first."""

    chunk: Chunk
    score: float

    @property
    def id(self) -> str:
        return self.chunk.id


def _detail(exc: BaseException) -> str:
    """One-line error detail with no trailing period, for safe embedding."""
    return str(exc).strip().rstrip(".") or type(exc).__name__


def _load_numpy() -> ModuleType:
    """Import NumPy with a readable install hint when it is absent."""
    try:
        import numpy as np
    except ModuleNotFoundError as exc:
        if exc.name == "numpy" or (exc.name or "").startswith("numpy."):
            raise RetrievalError(
                "the optional NumPy package is not installed, so "
                "search and eval cannot run. Install it "
                'with: python -m pip install -e ".[embeddings]"'
            ) from exc
        detail = _detail(exc)
        if exc.name:
            raise RetrievalError(
                "NumPy is installed but could not be imported because "
                f"its dependency {exc.name} is missing: {detail}. Try "
                'reinstalling the embeddings extra with: '
                'python -m pip install -e ".[embeddings]"'
            ) from exc
        raise RetrievalError(
            "NumPy is installed but could not be imported: "
            f"{detail}. Try reinstalling the embeddings extra with: "
            'python -m pip install -e ".[embeddings]"'
        ) from exc
    except ImportError as exc:
        raise RetrievalError(
            "NumPy is installed but could not be imported: "
            f"{_detail(exc)}. Try reinstalling the embeddings extra "
            'with: python -m pip install -e ".[embeddings]"'
        ) from exc
    return np


def _validate_top_k(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise RetrievalError(
            f"top_k must be a positive whole number, got {top_k!r}."
        )
    if top_k < 1:
        raise RetrievalError(f"top_k must be at least 1, got {top_k}.")
    return top_k


def _validate_vector(
    values: object, label: str, np: ModuleType
) -> list[float]:
    """Return ``values`` as checked floats, or raise a readable error.

    Only ordered numeric sequences are accepted — lists, tuples, and
    one-dimensional NumPy arrays — matching the ``Sequence`` contract
    the embedder returns. Sets, maps, text, and booleans are rejected
    instead of being silently scored.
    """
    malformed = f"{label} is malformed: expected an ordered list of numbers."
    items: list[object]
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise RetrievalError(malformed)
        items = values.tolist()
    elif isinstance(values, Sequence) and not isinstance(
        values, (str, bytes, bytearray)
    ):
        items = list(values)
    else:
        raise RetrievalError(malformed)
    if not items:
        raise RetrievalError(
            f"{label} is empty: expected at least one number."
        )
    checked: list[float] = []
    for value in items:
        if (
            isinstance(value, bool)
            or isinstance(value, np.bool_)
            or isinstance(value, (str, bytes, bytearray))
        ):
            raise RetrievalError(
                f"{label} is malformed: non-numeric value {value!r}."
            )
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise RetrievalError(
                f"{label} is malformed: non-numeric value {value!r}."
            ) from exc
        if not math.isfinite(number):
            raise RetrievalError(f"{label} contains a non-finite value.")
        checked.append(number)
    return checked


def _unit_vector(values: list[float], label: str, np: ModuleType):
    """Return a scale-safe unit vector for cosine scoring.

    Scaling by the largest component first keeps huge finite values
    from overflowing the norm and tiny subnormal values from
    underflowing it to a spurious zero. A zero scale means every
    component is zero, and a zero vector has no direction to compare.
    """
    array = np.array(values, dtype=float)
    scale = float(np.max(np.abs(array)))
    if scale == 0.0:
        raise RetrievalError(
            f"{label} has zero norm; cosine similarity needs a direction."
        )
    scaled = array / scale
    norm = float(np.linalg.norm(scaled))
    if not math.isfinite(norm):
        raise RetrievalError(f"{label} contains a non-finite value.")
    return scaled / norm


def search_chunks(
    embedded_chunks: Sequence[EmbeddedChunk],
    query_vector: Sequence[float],
    top_k: int = 3,
) -> list[SearchResult]:
    """Rank embedded chunks by exact cosine similarity to the query.

    Returns at most ``top_k`` results (fewer when there are not that
    many chunks), best score first. Equal scores keep input order, so
    the same inputs always give the same ranking. Raises
    :class:`RetrievalError` for a non-positive limit, no chunks, or a
    vector that is empty, malformed, non-finite, a different length
    from the query, or all zeros (which has no direction to compare).
    """
    limit = _validate_top_k(top_k)
    if not embedded_chunks:
        raise RetrievalError("no chunks to search.")

    np = _load_numpy()
    query = _validate_vector(query_vector, "query embedding", np)

    chunks: list[Chunk] = []
    rows: list[list[float]] = []
    for position, embedded in enumerate(embedded_chunks):
        try:
            chunk = embedded.chunk
            chunk_id = chunk.id
            raw_vector = embedded.vector
        except AttributeError as exc:
            raise RetrievalError(
                f"chunk at position {position + 1} is malformed: "
                "expected an embedded chunk with a vector."
            ) from exc
        values = _validate_vector(raw_vector, f"embedding for {chunk_id}", np)
        if len(values) != len(query):
            raise RetrievalError(
                f"embedding for {chunk_id} has {len(values)} values, "
                f"expected {len(query)} values to match the "
                "query embedding."
            )
        chunks.append(chunk)
        rows.append(values)

    query_unit = _unit_vector(query, "query embedding", np)
    chunk_units = np.array(
        [
            _unit_vector(row, f"embedding for {chunk.id}", np)
            for chunk, row in zip(chunks, rows, strict=True)
        ]
    )
    scores = chunk_units @ query_unit
    if not bool(np.all(np.isfinite(scores))):
        raise RetrievalError("cosine scores are not finite values.")
    clipped = np.clip(scores, -1.0, 1.0)

    order = sorted(range(len(chunks)), key=lambda i: (-float(clipped[i]), i))
    results: list[SearchResult] = []
    for index in order[: min(limit, len(chunks))]:
        score = float(clipped[index])
        if score == 0.0:
            score = 0.0
        results.append(SearchResult(chunk=chunks[index], score=score))
    return results


def retrieve(
    chunks: Sequence[Chunk],
    query: str,
    embedder: TextEmbedder,
    top_k: int = 3,
) -> list[SearchResult]:
    """Embed chunks and the question with one embedder, then rank them.

    The chunk texts are embedded in one batch (see
    :func:`rag_bot.embedder.embed_chunks`) and the question is
    embedded with the same embedder, so both sides use the same
    model. Raises :class:`RetrievalError` for a blank question or a
    non-positive limit before the embedder is called, and
    :class:`rag_bot.embedder.EmbeddingError` when the embedder fails
    or returns the wrong number of question vectors.
    """
    limit = _validate_top_k(top_k)
    if not isinstance(query, str) or not query.strip():
        raise RetrievalError("question must not be blank.")
    question = query.strip()

    # Fail before spending time embedding when NumPy is missing.
    _load_numpy()
    embedded = embed_chunks(chunks, embedder)
    try:
        raw_vectors = embedder.embed([question])
    except EmbeddingError:
        raise
    except Exception as exc:
        raise EmbeddingError(
            f"embedding model failed to embed the question: {_detail(exc)}."
        ) from exc
    try:
        query_vectors = list(raw_vectors)
    except TypeError as exc:
        raise EmbeddingError(
            "embedding model returned malformed embeddings for "
            "the question."
        ) from exc
    if len(query_vectors) != 1:
        raise EmbeddingError(
            f"embedding model returned {len(query_vectors)} vectors "
            "for the question, expected 1; refusing to search."
        )
    return search_chunks(embedded, query_vectors[0], top_k=limit)
