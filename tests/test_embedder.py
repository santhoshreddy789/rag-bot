import sys
import types

import pytest

from rag_bot.chunker import chunk_documents
from rag_bot.embedder import (
    DEFAULT_MODEL_NAME,
    EmbeddingError,
    SentenceTransformerEmbedder,
    TextEmbedder,
    embed_chunks,
)
from rag_bot.loader import Document


class FakeEmbedder:
    """Deterministic embedder: each vector encodes word and character counts."""

    def __init__(self, vectors=None):
        self.calls = []
        self._vectors = vectors

    def embed(self, texts):
        self.calls.append(list(texts))
        if self._vectors is not None:
            return [list(vector) for vector in self._vectors]
        return [[float(len(text.split())), float(len(text)), 0.5] for text in texts]


def sample_chunks():
    documents = [
        Document(source="b.txt", text="one two three four"),
        Document(source="a.txt", text="five six"),
    ]
    return chunk_documents(documents, chunk_words=2, overlap_words=0)


def install_fake_sentence_transformers(monkeypatch, model_class):
    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = model_class
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)


def block_sentence_transformers(monkeypatch, error):
    """Make ``import sentence_transformers`` raise ``error``, installed or not."""

    class Blocker:
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "sentence_transformers":
                raise error
            return None

    monkeypatch.setattr(sys, "meta_path", [Blocker(), *sys.meta_path])
    monkeypatch.delitem(sys.modules, "sentence_transformers", raising=False)


def single_chunk():
    documents = [Document(source="a.txt", text="one two")]
    return chunk_documents(documents, chunk_words=2, overlap_words=0)


def test_fake_and_real_embedders_satisfy_the_protocol():
    assert isinstance(FakeEmbedder(), TextEmbedder)
    assert isinstance(SentenceTransformerEmbedder(), TextEmbedder)


def test_embed_chunks_pairs_vectors_with_ids_in_input_order():
    chunks = sample_chunks()

    embedded = embed_chunks(chunks, FakeEmbedder())

    assert [item.id for item in embedded] == ["b.txt#1", "b.txt#2", "a.txt#1"]
    assert [item.chunk for item in embedded] == chunks
    assert [item.vector for item in embedded] == [
        (2.0, 7.0, 0.5),
        (2.0, 10.0, 0.5),
        (2.0, 8.0, 0.5),
    ]


def test_embed_chunks_batches_all_texts_once_in_order():
    fake = FakeEmbedder()

    embed_chunks(sample_chunks(), fake)

    assert fake.calls == [["one two", "three four", "five six"]]


def test_embed_chunks_rejects_empty_input_without_calling_embedder():
    fake = FakeEmbedder()

    with pytest.raises(EmbeddingError, match="no chunks to embed"):
        embed_chunks([], fake)

    assert fake.calls == []


@pytest.mark.parametrize("vector_count", [0, 2, 4])
def test_embed_chunks_rejects_count_mismatch(vector_count):
    fake = FakeEmbedder(vectors=[[1.0]] * vector_count)

    with pytest.raises(EmbeddingError, match="refusing to pair them up"):
        embed_chunks(sample_chunks(), fake)


def test_embed_chunks_rejects_an_empty_vector():
    fake = FakeEmbedder(vectors=[[1.0], [], [1.0]])

    with pytest.raises(EmbeddingError, match=r"empty vector for b\.txt#2"):
        embed_chunks(sample_chunks(), fake)


def test_embed_chunks_rejects_inconsistent_vector_lengths():
    fake = FakeEmbedder(vectors=[[1.0, 2.0], [1.0], [1.0, 2.0]])

    with pytest.raises(EmbeddingError, match="expected 2 values"):
        embed_chunks(sample_chunks(), fake)


def test_embed_chunks_rejects_non_numeric_values():
    fake = FakeEmbedder(vectors=[[1.0, "oops"]])

    with pytest.raises(EmbeddingError, match=r"non-numeric value 'oops' for a\.txt#1"):
        embed_chunks(single_chunk(), fake)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_embed_chunks_rejects_non_finite_values(bad_value):
    fake = FakeEmbedder(vectors=[[bad_value, 1.0]])

    with pytest.raises(EmbeddingError, match=r"non-finite value for a\.txt#1"):
        embed_chunks(single_chunk(), fake)


def test_sentence_transformer_embedder_uses_default_model_on_cpu(monkeypatch):
    loaded = []
    encoded_with = []

    class FakeModel:
        def __init__(self, model_name, device=None):
            loaded.append((model_name, device))

        def encode(self, texts, show_progress_bar=True):
            encoded_with.append((list(texts), show_progress_bar))
            return [[0.1, 0.2] for _ in texts]

    install_fake_sentence_transformers(monkeypatch, FakeModel)
    embedder = SentenceTransformerEmbedder()

    assert embedder.embed(["one two", "three"]) == [[0.1, 0.2], [0.1, 0.2]]
    # A second batch reuses the already-loaded model.
    assert embedder.embed(["four"]) == [[0.1, 0.2]]

    assert embedder.model_name == DEFAULT_MODEL_NAME
    assert loaded == [(DEFAULT_MODEL_NAME, "cpu")]
    assert encoded_with == [(["one two", "three"], False), (["four"], False)]


def test_sentence_transformer_embedder_missing_package_gives_install_hint(monkeypatch):
    block_sentence_transformers(
        monkeypatch,
        ModuleNotFoundError(
            "No module named 'sentence_transformers'", name="sentence_transformers"
        ),
    )

    with pytest.raises(EmbeddingError) as excinfo:
        SentenceTransformerEmbedder().embed(["one two"])

    message = str(excinfo.value)
    assert "is not installed" in message
    assert 'pip install -e ".[embeddings]"' in message


def test_sentence_transformer_embedder_missing_dependency_is_not_reported_missing(
    monkeypatch,
):
    block_sentence_transformers(
        monkeypatch,
        ModuleNotFoundError("No module named 'torch'", name="torch"),
    )

    with pytest.raises(EmbeddingError) as excinfo:
        SentenceTransformerEmbedder().embed(["one two"])

    message = str(excinfo.value)
    assert "is not installed" not in message
    assert "could not be imported" in message
    assert "torch" in message
    assert "No module named 'torch'" in message


def test_sentence_transformer_embedder_broken_import_reports_underlying_detail(
    monkeypatch,
):
    block_sentence_transformers(
        monkeypatch, ImportError("broken native library exploded.")
    )

    with pytest.raises(EmbeddingError) as excinfo:
        SentenceTransformerEmbedder().embed(["one two"])

    message = str(excinfo.value)
    assert "is not installed" not in message
    assert "could not be imported" in message
    assert "broken native library exploded" in message
    assert ".." not in message


def test_sentence_transformer_embedder_load_failure_is_clear(monkeypatch):
    class FailingModel:
        def __init__(self, model_name, device=None):
            raise RuntimeError("network is down.")

    install_fake_sentence_transformers(monkeypatch, FailingModel)

    with pytest.raises(
        EmbeddingError, match="could not load embedding model"
    ) as excinfo:
        SentenceTransformerEmbedder().embed(["one two"])

    message = str(excinfo.value)
    assert DEFAULT_MODEL_NAME in message
    assert "network is down" in message
    assert ".." not in message
    assert "HF_HUB_OFFLINE=1" in message


def test_sentence_transformer_embedder_inference_failure_is_clear(monkeypatch):
    class FailingModel:
        def __init__(self, model_name, device=None):
            pass

        def encode(self, texts, show_progress_bar=True):
            raise RuntimeError("boom")

    install_fake_sentence_transformers(monkeypatch, FailingModel)

    with pytest.raises(EmbeddingError, match="failed to embed 2 texts"):
        SentenceTransformerEmbedder().embed(["one", "two"])


def test_sentence_transformer_embedder_malformed_output_is_a_clear_error(monkeypatch):
    class BadModel:
        def __init__(self, model_name, device=None):
            pass

        def encode(self, texts, show_progress_bar=True):
            return None

    install_fake_sentence_transformers(monkeypatch, BadModel)

    with pytest.raises(EmbeddingError, match="returned malformed embeddings"):
        SentenceTransformerEmbedder().embed(["one"])


def test_sentence_transformer_embedder_non_finite_output_is_rejected(monkeypatch):
    class BadModel:
        def __init__(self, model_name, device=None):
            pass

        def encode(self, texts, show_progress_bar=True):
            return [[float("inf"), 0.0] for _ in texts]

    install_fake_sentence_transformers(monkeypatch, BadModel)

    with pytest.raises(EmbeddingError, match="non-finite value"):
        SentenceTransformerEmbedder().embed(["one"])


def test_sentence_transformer_embedder_rejects_empty_texts_without_loading(monkeypatch):
    loaded = []

    class FakeModel:
        def __init__(self, model_name, device=None):
            loaded.append(model_name)

    install_fake_sentence_transformers(monkeypatch, FakeModel)

    with pytest.raises(EmbeddingError, match="no texts to embed"):
        SentenceTransformerEmbedder().embed([])

    assert loaded == []
