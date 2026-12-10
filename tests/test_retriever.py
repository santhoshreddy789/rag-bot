import sys
import warnings

import pytest

from rag_bot.chunker import Chunk, chunk_documents
from rag_bot.embedder import EmbeddedChunk, EmbeddingError
from rag_bot.loader import Document
from rag_bot.retriever import RetrievalError, retrieve, search_chunks


class MappingEmbedder:
    """Fake embedder returning the vector mapped to each exact text."""

    def __init__(self, mapping, query_vectors=None):
        self.calls = []
        self._mapping = mapping
        self._query_vectors = query_vectors

    def embed(self, texts):
        texts = list(texts)
        self.calls.append(texts)
        if self._query_vectors is not None and len(texts) == 1:
            return [list(vector) for vector in self._query_vectors]
        return [list(self._mapping[text]) for text in texts]


def make_chunk(source, number, text):
    return Chunk(source=source, chunk_number=number, text=text)


def make_embedded(source, number, text, vector):
    return EmbeddedChunk(
        chunk=make_chunk(source, number, text), vector=tuple(vector)
    )


def sample_embedded():
    return [
        make_embedded("a.txt", 1, "same direction", [1.0, 0.0]),
        make_embedded("a.txt", 2, "long diagonal", [10.0, 10.0]),
        make_embedded("b.txt", 1, "sideways", [0.0, 5.0]),
        make_embedded("b.txt", 2, "opposite", [-3.0, 0.0]),
    ]


def block_numpy(monkeypatch):
    """Make ``import numpy`` report the package as absent."""

    class Blocker:
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "numpy" or fullname.startswith("numpy."):
                raise ModuleNotFoundError(
                    "No module named 'numpy'", name="numpy"
                )
            return None

    monkeypatch.setattr(sys, "meta_path", [Blocker(), *sys.meta_path])
    monkeypatch.delitem(sys.modules, "numpy", raising=False)


def test_search_ranks_by_cosine_not_by_dot_product():
    # The long chunk has the bigger dot product (10 vs 1) with the
    # query, but the aligned chunk points exactly the same way.
    embedded = [
        make_embedded("long.txt", 1, "long diagonal", [10.0, 10.0]),
        make_embedded("aligned.txt", 1, "same direction", [1.0, 0.0]),
    ]

    results = search_chunks(embedded, [1.0, 0.0], top_k=2)

    assert [result.id for result in results] == [
        "aligned.txt#1",
        "long.txt#1",
    ]
    assert results[0].score == pytest.approx(1.0)
    assert results[0].chunk.text == "same direction"
    assert results[1].score == pytest.approx(0.70710678, abs=1e-6)


def test_search_orders_positive_zero_and_negative_cosines():
    results = search_chunks(
        [
            make_embedded("b.txt", 2, "opposite", [-3.0, 0.0]),
            make_embedded("b.txt", 1, "sideways", [0.0, 5.0]),
            make_embedded("a.txt", 2, "diagonal", [1.0, 1.0]),
            make_embedded("a.txt", 1, "same direction", [5.0, 0.0]),
        ],
        [1.0, 0.0],
        top_k=4,
    )

    assert [result.id for result in results] == [
        "a.txt#1",
        "a.txt#2",
        "b.txt#1",
        "b.txt#2",
    ]
    assert [result.score for result in results] == pytest.approx(
        [1.0, 0.70710678, 0.0, -1.0], abs=1e-6
    )


def test_search_ties_keep_input_order():
    embedded = [
        make_embedded("a.txt", 1, "first", [2.0, 0.0]),
        make_embedded("a.txt", 2, "second", [5.0, 0.0]),
        make_embedded("b.txt", 1, "third", [1.0, 0.0]),
    ]

    results = search_chunks(embedded, [1.0, 0.0], top_k=3)

    assert [result.id for result in results] == ["a.txt#1", "a.txt#2", "b.txt#1"]
    assert all(result.score == pytest.approx(1.0) for result in results)

    reversed_results = search_chunks(
        list(reversed(embedded)), [1.0, 0.0], top_k=3
    )

    assert [result.id for result in reversed_results] == [
        "b.txt#1",
        "a.txt#2",
        "a.txt#1",
    ]


def test_search_defaults_to_three_results():
    results = search_chunks(sample_embedded(), [1.0, 0.0])

    assert [result.id for result in results] == ["a.txt#1", "a.txt#2", "b.txt#1"]


def test_search_top_k_caps_at_available_chunks():
    embedded = sample_embedded()

    assert len(search_chunks(embedded, [1.0, 0.0], top_k=99)) == 4
    assert [result.id for result in search_chunks(embedded, [1.0, 0.0], top_k=1)] == [
        "a.txt#1"
    ]


def test_search_accepts_numpy_vectors():
    np = pytest.importorskip("numpy")
    embedded = [
        EmbeddedChunk(
            chunk=make_chunk("a.txt", 1, "same direction"),
            vector=tuple(np.array([2.0, 0.0])),
        ),
        EmbeddedChunk(
            chunk=make_chunk("a.txt", 2, "sideways"),
            vector=tuple(np.array([0.0, 2.0])),
        ),
    ]

    results = search_chunks(embedded, np.array([1.0, 0.0]), top_k=2)

    assert [result.id for result in results] == ["a.txt#1", "a.txt#2"]
    assert results[0].score == pytest.approx(1.0)


def sample_chunks():
    documents = [
        Document(source="a.txt", text="one two"),
        Document(source="b.txt", text="three four"),
    ]
    return chunk_documents(documents, chunk_words=2, overlap_words=0)


def test_retrieve_embeds_chunks_and_question_with_the_same_embedder():
    fake = MappingEmbedder(
        {
            "one two": [1.0, 0.0],
            "three four": [0.0, 1.0],
            "which one matches?": [2.0, 0.0],
        }
    )

    results = retrieve(sample_chunks(), "  which one matches?  ", fake, top_k=2)

    assert [result.id for result in results] == ["a.txt#1", "b.txt#1"]
    assert results[0].score == pytest.approx(1.0)
    assert results[0].chunk.text == "one two"
    assert fake.calls == [["one two", "three four"], ["which one matches?"]]


@pytest.mark.parametrize("query", ["", "   ", "\t\n"])
def test_retrieve_rejects_blank_question_without_calling_embedder(query):
    fake = MappingEmbedder({})

    with pytest.raises(RetrievalError, match="question must not be blank"):
        retrieve(sample_chunks(), query, fake)

    assert fake.calls == []


@pytest.mark.parametrize("top_k", [0, -1, 1.5, "3", True, None])
def test_retrieve_rejects_bad_top_k_without_calling_embedder(top_k):
    fake = MappingEmbedder({})

    with pytest.raises(RetrievalError):
        retrieve(sample_chunks(), "a question?", fake, top_k=top_k)

    assert fake.calls == []


def test_retrieve_rejects_non_positive_top_k_with_a_clear_message():
    with pytest.raises(RetrievalError, match="top_k must be at least 1"):
        retrieve(sample_chunks(), "a question?", MappingEmbedder({}), top_k=0)


def test_retrieve_rejects_empty_chunks_without_calling_embedder():
    fake = MappingEmbedder({})

    with pytest.raises(EmbeddingError, match="no chunks to embed"):
        retrieve([], "a question?", fake)

    assert fake.calls == []


@pytest.mark.parametrize("query_vector_count", [0, 2])
def test_retrieve_rejects_wrong_number_of_question_vectors(query_vector_count):
    fake = MappingEmbedder(
        {"one two": [1.0, 0.0], "three four": [0.0, 1.0]},
        query_vectors=[[1.0, 0.0]] * query_vector_count,
    )

    with pytest.raises(EmbeddingError, match="for the question, expected 1"):
        retrieve(sample_chunks(), "a question?", fake)


def test_retrieve_wraps_unexpected_question_embedder_failure():
    class ExplodingOnQuestion:
        def embed(self, texts):
            if list(texts) == ["a question?"]:
                raise RuntimeError("boom")
            return [[1.0, 0.0] for _ in texts]

    with pytest.raises(EmbeddingError, match="failed to embed the question"):
        retrieve(sample_chunks(), "a question?", ExplodingOnQuestion())


def test_search_rejects_an_empty_chunk_list():
    with pytest.raises(RetrievalError, match="no chunks to search"):
        search_chunks([], [1.0, 0.0])


@pytest.mark.parametrize("top_k", [0, -2])
def test_search_rejects_non_positive_top_k(top_k):
    with pytest.raises(RetrievalError, match="top_k must be at least 1"):
        search_chunks(sample_embedded(), [1.0, 0.0], top_k=top_k)


def test_search_rejects_an_empty_query_vector():
    with pytest.raises(RetrievalError, match="query embedding is empty"):
        search_chunks(sample_embedded(), [])


def test_search_rejects_an_empty_chunk_vector():
    embedded = [make_embedded("a.txt", 1, "one two", [])]

    with pytest.raises(RetrievalError, match=r"embedding for a\.txt#1 is empty"):
        search_chunks(embedded, [1.0, 0.0])


def test_search_rejects_query_and_chunk_length_mismatch():
    embedded = [make_embedded("a.txt", 1, "one two", [1.0, 0.0])]

    with pytest.raises(RetrievalError, match="expected 3 values"):
        search_chunks(embedded, [1.0, 0.0, 0.0])


def test_search_rejects_inconsistent_chunk_lengths():
    embedded = [
        make_embedded("a.txt", 1, "one two", [1.0, 0.0]),
        make_embedded("a.txt", 2, "three four", [1.0, 0.0, 0.0]),
    ]

    with pytest.raises(RetrievalError, match=r"embedding for a\.txt#2 has 3 values"):
        search_chunks(embedded, [1.0, 0.0])


@pytest.mark.parametrize(
    "query_vector",
    [
        [1.0, "oops"],
        [1.0, None],
        [1.0, True],
        [[1.0, 0.0]],
        "oops",
        1.0,
        None,
    ],
)
def test_search_rejects_malformed_query_vectors(query_vector):
    with pytest.raises(RetrievalError, match="query embedding is malformed"):
        search_chunks(sample_embedded(), query_vector)


def test_search_rejects_malformed_chunk_vectors():
    embedded = [make_embedded("a.txt", 1, "one two", [1.0, "oops"])]

    with pytest.raises(RetrievalError, match="is malformed: non-numeric"):
        search_chunks(embedded, [1.0, 0.0])


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_search_rejects_non_finite_query_values(bad_value):
    with pytest.raises(RetrievalError, match="query embedding contains a non-finite"):
        search_chunks(sample_embedded(), [bad_value, 0.0])


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_search_rejects_non_finite_chunk_values(bad_value):
    embedded = [make_embedded("a.txt", 1, "one two", [bad_value, 0.0])]

    with pytest.raises(RetrievalError, match="contains a non-finite"):
        search_chunks(embedded, [1.0, 0.0])


def test_search_rejects_zero_norm_query_vector():
    with pytest.raises(RetrievalError, match="query embedding has zero norm"):
        search_chunks(sample_embedded(), [0.0, 0.0])


def test_search_rejects_zero_norm_chunk_vector():
    embedded = [
        make_embedded("a.txt", 1, "one two", [1.0, 0.0]),
        make_embedded("a.txt", 2, "three four", [0.0, 0.0]),
    ]

    with pytest.raises(RetrievalError, match=r"a\.txt#2 has zero norm"):
        search_chunks(embedded, [1.0, 0.0])


def test_search_missing_numpy_gives_install_hint(monkeypatch):
    block_numpy(monkeypatch)

    with pytest.raises(RetrievalError) as excinfo:
        search_chunks(sample_embedded(), [1.0, 0.0])

    message = str(excinfo.value)
    assert "NumPy is not installed" in message or "not installed" in message
    assert 'pip install -e ".[embeddings]"' in message


@pytest.mark.parametrize(
    "query_vector",
    [{1.0, 0.0}, {0: 1.0, 1: 0.0}, (value for value in [1.0, 0.0])],
)
def test_search_rejects_unordered_or_non_sequence_query_vectors(query_vector):
    with pytest.raises(RetrievalError, match="query embedding is malformed"):
        search_chunks(sample_embedded(), query_vector)


def test_search_rejects_unordered_chunk_vectors():
    embedded = [
        EmbeddedChunk(
            chunk=make_chunk("a.txt", 1, "one two"),
            vector={1.0, 0.0},
        )
    ]

    with pytest.raises(
        RetrievalError, match=r"embedding for a\.txt#1 is malformed"
    ):
        search_chunks(embedded, [1.0, 0.0])


def test_search_rejects_numpy_boolean_values():
    np = pytest.importorskip("numpy")

    with pytest.raises(RetrievalError, match="malformed: non-numeric"):
        search_chunks(sample_embedded(), [1.0, np.bool_(True)])
    with pytest.raises(RetrievalError, match="malformed: non-numeric"):
        search_chunks(sample_embedded(), np.array([True, False]))


def test_search_handles_extreme_vector_scales():
    tiny = 5e-324  # Smallest subnormal float64 value.
    huge = [make_embedded("huge.txt", 1, "huge aligned", [1e308, 1e308])]
    tiny_chunk = [make_embedded("tiny.txt", 1, "tiny aligned", [tiny, 0.0])]

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        huge_results = search_chunks(huge, [1.0, 1.0], top_k=1)
        tiny_results = search_chunks(tiny_chunk, [1.0, 0.0], top_k=1)
        tiny_query_results = search_chunks(tiny_chunk, [tiny, 0.0], top_k=1)

    assert huge_results[0].score == pytest.approx(1.0)
    assert tiny_results[0].score == pytest.approx(1.0)
    assert tiny_query_results[0].score == pytest.approx(1.0)
