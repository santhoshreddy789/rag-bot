"""Split documents into small, bounded, word-based chunks.

The rule is deliberately simple: count words (whitespace separated),
take up to ``chunk_words`` words per chunk, then step forward by
``chunk_words - overlap_words`` words so the start of the next chunk
repeats the last ``overlap_words`` words of the previous chunk. The
final chunk may be shorter. The same input always gives the same
chunks in the same order.
"""

from dataclasses import dataclass

from rag_bot.loader import Document


@dataclass(frozen=True)
class Chunk:
    """One piece of a document, with a stable ID for later citation."""

    source: str
    chunk_number: int
    text: str

    @property
    def id(self) -> str:
        return f"{self.source}#{self.chunk_number}"


def validate_settings(chunk_words: int, overlap_words: int) -> None:
    if chunk_words < 1:
        raise ValueError(f"chunk_words must be at least 1, got {chunk_words}.")
    if overlap_words < 0:
        raise ValueError(f"overlap_words must be at least 0, got {overlap_words}.")
    if overlap_words >= chunk_words:
        raise ValueError(
            f"overlap_words ({overlap_words}) must be smaller than "
            f"chunk_words ({chunk_words})."
        )


def chunk_text(
    text: str,
    source: str,
    chunk_words: int = 40,
    overlap_words: int = 5,
) -> list[Chunk]:
    """Split ``text`` from ``source`` into chunks of at most ``chunk_words``."""
    validate_settings(chunk_words, overlap_words)
    words = text.split()
    if not words:
        return []

    step = chunk_words - overlap_words
    chunks: list[Chunk] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_words, len(words))
        chunks.append(
            Chunk(
                source=source,
                chunk_number=len(chunks) + 1,
                text=" ".join(words[start:end]),
            )
        )
        if end == len(words):
            break
        start += step
    return chunks


def chunk_documents(
    documents: list[Document],
    chunk_words: int = 40,
    overlap_words: int = 5,
) -> list[Chunk]:
    """Chunk every document, keeping document order and per-file numbering."""
    validate_settings(chunk_words, overlap_words)
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(
            chunk_text(
                document.text,
                source=document.source,
                chunk_words=chunk_words,
                overlap_words=overlap_words,
            )
        )
    return chunks
