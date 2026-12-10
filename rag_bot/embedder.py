"""Turn chunk text into numeric vectors (embeddings) with a local model.

The embedding model is optional and loaded lazily: importing this
module, and the ``chunk`` command, never import ``sentence-transformers``.
Install it only for the ``embed`` and ``search`` commands with::

    python -m pip install -e ".[embeddings]"

The same model and interface embed document chunks now and, in a later
step, questions — comparing vectors only makes sense when both sides
come from the same model.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from rag_bot.chunker import Chunk

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_DEVICE = "cpu"


class EmbeddingError(RuntimeError):
    """Raised when text cannot be embedded."""


def _detail(exc: BaseException) -> str:
    """One-line error detail with no trailing period, for safe embedding."""
    return str(exc).strip().rstrip(".") or type(exc).__name__


@runtime_checkable
class TextEmbedder(Protocol):
    """Batch embedding interface shared by chunks and future questions.

    ``embed`` takes texts in order and returns one vector per text, in
    the same order. Each vector is a list of floats; with the default
    model every vector has 384 values.
    """

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class EmbeddedChunk:
    """A chunk paired with its embedding vector, in input order."""

    chunk: Chunk
    vector: tuple[float, ...]

    @property
    def id(self) -> str:
        return self.chunk.id


def embed_chunks(
    chunks: Sequence[Chunk], embedder: TextEmbedder
) -> list[EmbeddedChunk]:
    """Embed every chunk in one batch, keeping vectors paired with IDs.

    Raises :class:`EmbeddingError` — never a partial result — when there
    are no chunks, when the embedder returns a different number of
    vectors than it was given texts, or when a vector is empty, a
    different length from the others, or holds a non-numeric or
    non-finite value.
    """
    if not chunks:
        raise EmbeddingError("no chunks to embed.")

    try:
        vectors = list(embedder.embed([chunk.text for chunk in chunks]))
    except EmbeddingError:
        raise
    except Exception as exc:
        raise EmbeddingError(
            f"embedding model failed to embed {len(chunks)} chunks: "
            f"{_detail(exc)}."
        ) from exc

    if len(vectors) != len(chunks):
        raise EmbeddingError(
            f"embedding model returned {len(vectors)} vectors for "
            f"{len(chunks)} chunks; refusing to pair them up."
        )

    embedded: list[EmbeddedChunk] = []
    dimension: int | None = None
    for chunk, vector in zip(chunks, vectors, strict=True):
        try:
            items = list(vector)
        except TypeError as exc:
            raise EmbeddingError(
                f"embedding model returned a malformed vector for {chunk.id}."
            ) from exc
        if not items:
            raise EmbeddingError(
                f"embedding model returned an empty vector for {chunk.id}."
            )
        values: list[float] = []
        for value in items:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise EmbeddingError(
                    f"embedding model returned a non-numeric value "
                    f"{value!r} for {chunk.id}."
                )
            if not math.isfinite(value):
                raise EmbeddingError(
                    f"embedding model returned a non-finite value "
                    f"for {chunk.id}."
                )
            values.append(value if isinstance(value, float) else float(value))
        if dimension is None:
            dimension = len(values)
        elif len(values) != dimension:
            raise EmbeddingError(
                f"embedding model returned a {len(values)}-value vector "
                f"for {chunk.id}, expected {dimension} values."
            )
        embedded.append(EmbeddedChunk(chunk=chunk, vector=tuple(values)))
    return embedded


class SentenceTransformerEmbedder:
    """Embed texts with a local Sentence Transformers model on CPU.

    The model is downloaded on first use if it is not already in the
    local cache, so the first run needs a network connection. Later
    runs reuse the cache; set ``HF_HUB_OFFLINE=1`` to run from the
    cache only and fail rather than download anything.
    """

    _model: "SentenceTransformer | None"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str = DEFAULT_DEVICE,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._model = None

    def _load_model(self) -> "SentenceTransformer":
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ModuleNotFoundError as exc:
            if exc.name == "sentence_transformers":
                raise EmbeddingError(
                    "the optional sentence-transformers package is not "
                    "installed, so local embeddings cannot run. Install it "
                    'with: python -m pip install -e ".[embeddings]"'
                ) from exc
            detail = _detail(exc)
            if exc.name:
                raise EmbeddingError(
                    "sentence-transformers is installed but could not be "
                    f"imported because its dependency {exc.name} is missing: "
                    f"{detail}. Try reinstalling the embeddings extra with: "
                    'python -m pip install -e ".[embeddings]"'
                ) from exc
            raise EmbeddingError(
                "sentence-transformers is installed but could not be "
                f"imported: {detail}. Try reinstalling the embeddings "
                'extra with: python -m pip install -e ".[embeddings]"'
            ) from exc
        except ImportError as exc:
            raise EmbeddingError(
                "sentence-transformers is installed but could not be "
                f"imported: {_detail(exc)}. Try reinstalling the "
                'embeddings extra with: python -m pip install -e ".[embeddings]"'
            ) from exc
        try:
            self._model = SentenceTransformer(self.model_name, device=self.device)
        except Exception as exc:
            raise EmbeddingError(
                f"could not load embedding model {self.model_name} "
                f"on {self.device}: {_detail(exc)}. The first run downloads "
                "the model and needs a network connection; later runs use "
                "the local cache, or set HF_HUB_OFFLINE=1 to use the "
                "cache only."
            ) from exc
        return self._model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            raise EmbeddingError("no texts to embed.")
        model = self._load_model()
        try:
            encoded = model.encode(list(texts), show_progress_bar=False)
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(
                f"embedding model {self.model_name} failed to embed "
                f"{len(texts)} texts: {_detail(exc)}."
            ) from exc
        return self._convert(encoded)

    def _convert(self, encoded: object) -> list[list[float]]:
        """Convert model output to float lists in one checked place.

        numpy arrays arrive via ``tolist()`` as plain Python numbers;
        anything else that is not a real, finite number is rejected
        here so callers never see a raw conversion traceback.
        """
        try:
            rows: Any = encoded.tolist() if hasattr(encoded, "tolist") else encoded
            vectors: list[list[float]] = []
            for row in rows:
                vector: list[float] = []
                for value in row:
                    if isinstance(value, bool) or not isinstance(value, Real):
                        raise EmbeddingError(
                            f"embedding model {self.model_name} returned "
                            f"malformed embeddings: non-numeric value "
                            f"{value!r}."
                        )
                    number = float(value)
                    if not math.isfinite(number):
                        raise EmbeddingError(
                            f"embedding model {self.model_name} returned "
                            f"malformed embeddings: non-finite value "
                            f"{value!r}."
                        )
                    vector.append(number)
                vectors.append(vector)
            return vectors
        except EmbeddingError:
            raise
        except (TypeError, ValueError, AttributeError) as exc:
            raise EmbeddingError(
                f"embedding model {self.model_name} returned malformed "
                f"embeddings: {_detail(exc)}."
            ) from exc
