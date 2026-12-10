"""Measure retrieval with labeled questions: hit rate at k.

Each labeled question names the document(s) that should answer it, by
their path relative to the corpus folder — never by chunk number, so
changing chunk boundaries does not invalidate a label. A question is a
hit when any chunk from an expected document appears among the first
``k`` retrieved chunks. The denominator is the number of questions:
each question contributes at most one hit, however many expected
chunks or documents the results contain.

The corpus chunks are embedded once per run and every question is
embedded with the same embedder, then ranked with the same cosine
search as the ``search`` command (see ``rag_bot.retriever``). Nothing
is stored, and only retrieval is measured — no answers are generated.
"""

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from rag_bot.chunker import Chunk
from rag_bot.embedder import EmbeddingError, TextEmbedder, embed_chunks
from rag_bot.retriever import _load_numpy, search_chunks

DEFAULT_TOP_K = 3


class EvalError(ValueError):
    """Raised when labeled questions cannot be used for evaluation."""


@dataclass(frozen=True)
class LabeledQuestion:
    """One question and the corpus-relative document path(s) that answer it."""

    question: str
    expected_sources: tuple[str, ...]


@dataclass(frozen=True)
class QuestionOutcome:
    """The retrieval result for one labeled question, in dataset order."""

    question: str
    expected_sources: tuple[str, ...]
    returned_ids: tuple[str, ...]
    hit: bool


@dataclass(frozen=True)
class EvalReport:
    """Hit rate at k over every labeled question, in dataset order."""

    top_k: int
    outcomes: tuple[QuestionOutcome, ...]

    @property
    def total(self) -> int:
        return len(self.outcomes)

    @property
    def hits(self) -> int:
        return sum(1 for outcome in self.outcomes if outcome.hit)

    @property
    def percentage(self) -> float:
        if not self.outcomes:
            return 0.0
        return 100.0 * self.hits / len(self.outcomes)


def _detail(exc: BaseException) -> str:
    """One-line error detail with no trailing period, for safe embedding."""
    return str(exc).strip().rstrip(".") or type(exc).__name__


def load_questions(path: str | Path) -> list[LabeledQuestion]:
    """Load labeled questions from a small JSON file.

    The file must hold one JSON object with a ``questions`` list; each
    entry is an object with a non-blank ``question`` string and a
    non-empty ``expected_sources`` list of document paths relative to
    the corpus folder. Repeated paths within one question count once.
    Raises :class:`EvalError` with a readable message when the file is
    unreadable, is not valid JSON, or any entry is malformed, blank,
    or missing its label — before any embedding or scoring happens.
    """
    root = Path(path)
    if not root.exists():
        raise EvalError(
            f"questions file does not exist: {root}. Create a JSON file "
            'like examples/questions.json, or pass --questions with a '
            "path to one."
        )
    if not root.is_file():
        raise EvalError(
            f"questions path is not a file: {root}. Expected a JSON "
            "file like examples/questions.json."
        )
    try:
        text = root.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise EvalError(
            f"could not read {root} as UTF-8 text ({exc.reason}). "
            "Please save the file as UTF-8 and try again."
        ) from exc
    except OSError as exc:
        raise EvalError(
            f"could not read questions file {root}: {exc.strerror or exc}."
        ) from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise EvalError(
            f"could not read {root} as JSON: {exc.msg} at line "
            f"{exc.lineno} column {exc.colno}. Fix the JSON and try again."
        ) from exc

    if not isinstance(data, dict):
        raise EvalError(
            f"{root} must contain a JSON object like "
            '{"questions": [...]}.'
        )
    unknown_top = sorted(set(data) - {"questions"})
    if unknown_top:
        raise EvalError(
            "questions file has unknown field(s): "
            f"{', '.join(unknown_top)}; only 'questions' is allowed."
        )
    if "questions" not in data:
        raise EvalError(
            f"{root} is missing a 'questions' list. Start the file "
            'with {"questions": [...]}.'
        )
    raw_questions = data["questions"]
    if not isinstance(raw_questions, list):
        raise EvalError("'questions' must be a list of labeled questions.")
    if not raw_questions:
        raise EvalError(
            "'questions' list is empty: add at least one labeled question."
        )

    questions: list[LabeledQuestion] = []
    for number, entry in enumerate(raw_questions, start=1):
        where = f"question {number}"
        if not isinstance(entry, dict):
            raise EvalError(
                f"{where} must be an object with 'question' and "
                "'expected_sources'."
            )
        unknown = sorted(set(entry) - {"question", "expected_sources"})
        if unknown:
            raise EvalError(
                f"{where} has unknown field(s): {', '.join(unknown)}; "
                "only 'question' and 'expected_sources' are allowed."
            )
        if "question" not in entry:
            raise EvalError(
                f"{where} is missing a 'question'. Add the question "
                "text as a string."
            )
        question = entry["question"]
        if not isinstance(question, str) or not question.strip():
            raise EvalError(f"{where} must have a non-blank 'question' string.")
        if "expected_sources" not in entry:
            raise EvalError(
                f"{where} is missing 'expected_sources': list the "
                "document path(s) relative to the corpus folder that "
                "answer it."
            )
        expected = entry["expected_sources"]
        if not isinstance(expected, list) or not expected:
            raise EvalError(
                f"{where} must have 'expected_sources' as a non-empty "
                "list of document paths."
            )
        sources: list[str] = []
        for item in expected:
            if not isinstance(item, str) or not item.strip():
                raise EvalError(
                    f"{where} has a blank or non-string entry in "
                    "'expected_sources'."
                )
            source = item.strip()
            if source not in sources:
                sources.append(source)
        questions.append(
            LabeledQuestion(
                question=question.strip(), expected_sources=tuple(sources)
            )
        )
    return questions


def validate_labels(
    questions: Sequence[LabeledQuestion], available_sources: Iterable[str]
) -> None:
    """Check every label names a document in the corpus.

    Raises :class:`EvalError` listing every expected source that is
    not in the corpus, so a typo becomes a clear error instead of a
    misleading miss. Labels are corpus-relative document paths with
    no chunk number; changing chunk boundaries never affects them.
    """
    available = set(available_sources)
    missing: list[str] = []
    for labeled in questions:
        for source in labeled.expected_sources:
            if source not in available and source not in missing:
                missing.append(source)
    if missing:
        raise EvalError(
            "expected source(s) not found in the corpus: "
            f"{', '.join(missing)}. Labels must be document paths "
            "relative to the corpus folder, without a #chunk number "
            "(for example guides/growing-tomatoes.txt)."
        )


def _validate_top_k(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise EvalError(f"top_k must be a positive whole number, got {top_k!r}.")
    if top_k < 1:
        raise EvalError(f"top_k must be at least 1, got {top_k}.")
    return top_k


def evaluate(
    chunks: Sequence[Chunk],
    questions: Sequence[LabeledQuestion],
    embedder: TextEmbedder,
    top_k: int = DEFAULT_TOP_K,
) -> EvalReport:
    """Score retrieval for every question, embedding the corpus once.

    The chunks are embedded in one batch, each question is embedded
    with the same embedder, and chunks are ranked by the same cosine
    search as ``search``. A question is a hit when any chunk from an
    expected document is among the first ``top_k`` results; multiple
    expected matches still count once, and the denominator is the
    number of questions. Outcomes keep dataset order.

    Raises :class:`EvalError` for a non-positive limit, no questions,
    no chunks, blank questions, or labels outside the corpus — all
    checked before the embedder is called — and propagates
    :class:`rag_bot.embedder.EmbeddingError` and
    :class:`RetrievalError` when embedding or ranking fails, so a
    failed run never yields a partial report.
    """
    limit = _validate_top_k(top_k)
    if not questions:
        raise EvalError("no questions to evaluate.")
    for number, labeled in enumerate(questions, start=1):
        if not isinstance(labeled.question, str) or not labeled.question.strip():
            raise EvalError(f"question {number} must not be blank.")
        if not labeled.expected_sources or any(
            not isinstance(source, str) or not source.strip()
            for source in labeled.expected_sources
        ):
            raise EvalError(
                f"question {number} must have at least one expected source."
            )
    if not chunks:
        raise EvalError("no chunks to evaluate against.")
    validate_labels(questions, {chunk.source for chunk in chunks})

    # Fail before spending time embedding when NumPy is missing.
    _load_numpy()
    embedded = embed_chunks(chunks, embedder)
    try:
        raw_vectors = embedder.embed([labeled.question for labeled in questions])
    except EmbeddingError:
        raise
    except Exception as exc:
        raise EmbeddingError(
            f"embedding model failed to embed the questions: {_detail(exc)}."
        ) from exc
    try:
        vectors = list(raw_vectors)
    except TypeError as exc:
        raise EmbeddingError(
            "embedding model returned malformed embeddings for the questions."
        ) from exc
    if len(vectors) != len(questions):
        raise EmbeddingError(
            f"embedding model returned {len(vectors)} vectors for "
            f"{len(questions)} questions, expected {len(questions)}; "
            "refusing to evaluate."
        )

    outcomes: list[QuestionOutcome] = []
    for labeled, vector in zip(questions, vectors, strict=True):
        results = search_chunks(embedded, vector, top_k=limit)
        expected = set(labeled.expected_sources)
        hit = any(result.chunk.source in expected for result in results)
        outcomes.append(
            QuestionOutcome(
                question=labeled.question,
                expected_sources=tuple(labeled.expected_sources),
                returned_ids=tuple(result.id for result in results),
                hit=hit,
            )
        )
    return EvalReport(top_k=limit, outcomes=tuple(outcomes))
