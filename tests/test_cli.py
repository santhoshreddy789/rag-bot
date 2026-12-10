import sys

from rag_bot.cli import main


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


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_chunk_command_prints_stable_ids_in_order(tmp_path, capsys):
    write(tmp_path / "b.txt", "three four")
    write(tmp_path / "a.txt", "one two")

    exit_code = main(
        ["chunk", str(tmp_path), "--chunk-words", "2", "--overlap-words", "0"]
    )

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "[a.txt#1]\none two\n" in out
    assert "[b.txt#1]\nthree four\n" in out
    assert out.index("[a.txt#1]") < out.index("[b.txt#1]")


def test_chunk_command_accepts_a_single_file(tmp_path, capsys):
    file = write(tmp_path / "notes.txt", "hello there world")

    exit_code = main(
        [
            "chunk",
            str(file),
            "--chunk-words",
            "2",
            "--overlap-words",
            "0",
        ]
    )

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "[notes.txt#1]\nhello there\n" in out
    assert "[notes.txt#2]\nworld\n" in out


def test_chunk_command_missing_path_is_a_readable_error(tmp_path, capsys):
    exit_code = main(["chunk", str(tmp_path / "missing")])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Error:" in captured.err
    assert "does not exist" in captured.err
    assert captured.out == ""


def test_chunk_command_bad_settings_are_a_readable_error(tmp_path, capsys):
    write(tmp_path / "a.txt", "one two three")

    exit_code = main(
        ["chunk", str(tmp_path), "--chunk-words", "2", "--overlap-words", "2"]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "must be smaller than" in captured.err


def test_chunk_command_no_documents_is_a_readable_error(tmp_path, capsys):
    exit_code = main(["chunk", str(tmp_path)])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "no usable documents" in captured.err


def test_embed_command_prints_id_length_and_preview_in_order(tmp_path, capsys):
    write(tmp_path / "a.txt", "one two")
    write(tmp_path / "b.txt", "three four five")
    fake = FakeEmbedder()

    exit_code = main(
        ["embed", str(tmp_path), "--chunk-words", "2", "--overlap-words", "0"],
        embedder=fake,
    )

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "[a.txt#1] (3 values; preview of first 3: [2.0000, 7.0000, 0.5000])" in out
    assert "[b.txt#1] (3 values; preview of first 3: [2.0000, 10.0000, 0.5000])" in out
    assert "[b.txt#2] (3 values; preview of first 3: [1.0000, 4.0000, 0.5000])" in out
    assert out.index("[a.txt#1]") < out.index("[b.txt#1]") < out.index("[b.txt#2]")
    assert "one two" not in out
    assert "three four" not in out
    assert fake.calls == [["one two", "three four", "five"]]


def test_embed_command_prints_only_a_preview_of_long_vectors(tmp_path, capsys):
    write(tmp_path / "a.txt", "one two")
    fake = FakeEmbedder(vectors=[[float(i) for i in range(10)]])

    exit_code = main(["embed", str(tmp_path)], embedder=fake)

    out = capsys.readouterr().out
    assert exit_code == 0
    assert (
        "[a.txt#1] (10 values; preview of first 5: "
        "[0.0000, 1.0000, 2.0000, 3.0000, 4.0000])" in out
    )
    assert "9.0000" not in out


def test_embed_command_accepts_a_single_file(tmp_path, capsys):
    file = write(tmp_path / "notes.txt", "hello there world")
    fake = FakeEmbedder()

    exit_code = main(
        ["embed", str(file), "--chunk-words", "2", "--overlap-words", "0"],
        embedder=fake,
    )

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "[notes.txt#1]" in out
    assert "[notes.txt#2]" in out
    assert fake.calls == [["hello there", "world"]]


def test_embed_command_count_mismatch_prints_nothing_to_stdout(tmp_path, capsys):
    write(tmp_path / "a.txt", "one two")
    fake = FakeEmbedder(vectors=[])

    exit_code = main(["embed", str(tmp_path)], embedder=fake)

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "Error:" in captured.err
    assert "returned 0 vectors for 1 chunks" in captured.err


def block_sentence_transformers(monkeypatch):
    """Make ``import sentence_transformers`` report the package as absent."""

    class Blocker:
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "sentence_transformers":
                raise ModuleNotFoundError(
                    "No module named 'sentence_transformers'",
                    name="sentence_transformers",
                )
            return None

    monkeypatch.setattr(sys, "meta_path", [Blocker(), *sys.meta_path])
    monkeypatch.delitem(sys.modules, "sentence_transformers", raising=False)


def test_embed_command_missing_dependency_is_a_readable_error(
    tmp_path, capsys, monkeypatch
):
    write(tmp_path / "a.txt", "one two")
    block_sentence_transformers(monkeypatch)

    exit_code = main(["embed", str(tmp_path)])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "Error:" in captured.err
    assert "not installed" in captured.err
    assert 'pip install -e ".[embeddings]"' in captured.err


def test_embed_command_bad_settings_do_not_call_embedder(tmp_path, capsys):
    write(tmp_path / "a.txt", "one two three")
    fake = FakeEmbedder()

    exit_code = main(
        ["embed", str(tmp_path), "--chunk-words", "2", "--overlap-words", "2"],
        embedder=fake,
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "must be smaller than" in captured.err
    assert fake.calls == []


def test_embed_command_missing_path_is_a_readable_error(tmp_path, capsys):
    fake = FakeEmbedder()

    exit_code = main(["embed", str(tmp_path / "missing")], embedder=fake)

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "does not exist" in captured.err
    assert captured.out == ""
    assert fake.calls == []
