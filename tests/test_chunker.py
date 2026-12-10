import pytest

from rag_bot.chunker import chunk_documents, chunk_text
from rag_bot.loader import Document


def test_chunk_boundaries_without_overlap():
    chunks = chunk_text(
        "one two three four five", source="a.txt", chunk_words=2, overlap_words=0
    )

    assert [chunk.text for chunk in chunks] == ["one two", "three four", "five"]
    assert [chunk.id for chunk in chunks] == ["a.txt#1", "a.txt#2", "a.txt#3"]


def test_chunk_boundaries_with_overlap():
    chunks = chunk_text(
        "one two three four five six seven",
        source="notes.txt",
        chunk_words=3,
        overlap_words=1,
    )

    assert [chunk.text for chunk in chunks] == [
        "one two three",
        "three four five",
        "five six seven",
    ]
    assert [chunk.chunk_number for chunk in chunks] == [1, 2, 3]


def test_short_text_is_one_chunk():
    chunks = chunk_text("just two words", source="a.txt", chunk_words=40)

    assert len(chunks) == 1
    assert chunks[0].text == "just two words"
    assert chunks[0].id == "a.txt#1"


def test_exact_fit_has_no_extra_partial_chunk():
    chunks = chunk_text(
        "one two three four", source="a.txt", chunk_words=2, overlap_words=1
    )

    assert [chunk.text for chunk in chunks] == ["one two", "two three", "three four"]


def test_empty_text_has_no_chunks():
    assert chunk_text("  \n ", source="a.txt") == []


@pytest.mark.parametrize(
    ("chunk_words", "overlap_words", "message"),
    [
        (0, 0, "chunk_words must be at least 1"),
        (3, -1, "overlap_words must be at least 0"),
        (3, 3, "must be smaller than"),
        (3, 4, "must be smaller than"),
    ],
)
def test_invalid_settings_give_readable_errors(chunk_words, overlap_words, message):
    with pytest.raises(ValueError, match=message):
        chunk_text("one two three", "a.txt", chunk_words, overlap_words)


def test_chunk_documents_keeps_order_and_restarts_numbering():
    documents = [
        Document(source="b.txt", text="one two three four"),
        Document(source="a.txt", text="five six"),
    ]

    chunks = chunk_documents(documents, chunk_words=2, overlap_words=0)

    assert [chunk.id for chunk in chunks] == ["b.txt#1", "b.txt#2", "a.txt#1"]
    assert [chunk.text for chunk in chunks] == ["one two", "three four", "five six"]


def test_chunking_is_deterministic():
    text = " ".join(f"word{i}" for i in range(50))

    first = chunk_text(text, source="a.txt", chunk_words=7, overlap_words=2)
    second = chunk_text(text, source="a.txt", chunk_words=7, overlap_words=2)

    assert first == second
    assert all(len(chunk.text.split()) <= 7 for chunk in first)
