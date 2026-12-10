import subprocess
import sys
import textwrap
from pathlib import Path

from rag_bot.cli import main
from rag_bot.generator import GeneratedAnswer, GenerationError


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


class MappingEmbedder:
    """Fake embedder for search: returns the vector mapped to each text."""

    def __init__(self, mapping):
        self.calls = []
        self._mapping = mapping

    def embed(self, texts):
        self.calls.append(list(texts))
        return [list(self._mapping[text]) for text in texts]


class KeywordEmbedder:
    """Fake embedder for the sample docs: tomatoes point one way."""

    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))
        vectors = []
        for text in texts:
            lowered = text.lower()
            if "tomato" in lowered or "sun" in lowered:
                vectors.append([1.0, 0.0])
            elif "library" in lowered or "book" in lowered:
                vectors.append([0.0, 1.0])
            else:
                vectors.append([-1.0, 0.0])
        return vectors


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


def repo_root():
    return Path(__file__).resolve().parent.parent


def test_search_command_ranks_by_cosine_printing_id_score_and_text(
    tmp_path, capsys
):
    write(tmp_path / "a.txt", "one two")
    write(tmp_path / "b.txt", "three four")
    fake = MappingEmbedder(
        {
            "one two": [1.0, 0.0],
            "three four": [10.0, 10.0],
            "aligned question?": [1.0, 0.0],
        }
    )

    exit_code = main(
        [
            "search",
            "aligned question?",
            "--path",
            str(tmp_path),
            "--chunk-words",
            "2",
            "--overlap-words",
            "0",
            "--top-k",
            "2",
        ],
        embedder=fake,
    )

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "[a.txt#1] (score: 1.0000)\none two\n" in out
    assert "[b.txt#1] (score: 0.7071)\nthree four\n" in out
    assert out.index("[a.txt#1]") < out.index("[b.txt#1]")
    assert fake.calls == [["one two", "three four"], ["aligned question?"]]


def test_search_command_defaults_to_top_three(tmp_path, capsys):
    write(tmp_path / "a.txt", "one two")
    write(tmp_path / "b.txt", "three four")
    write(tmp_path / "c.txt", "five six")
    write(tmp_path / "d.txt", "seven eight")
    fake = MappingEmbedder(
        {
            "one two": [1.0, 0.0],
            "three four": [1.0, 1.0],
            "five six": [0.0, 1.0],
            "seven eight": [-1.0, 0.0],
            "a question?": [1.0, 0.0],
        }
    )

    exit_code = main(
        ["search", "a question?", "--path", str(tmp_path)], embedder=fake
    )

    out = capsys.readouterr().out
    assert exit_code == 0
    assert out.count("(score:") == 3
    assert "[a.txt#1] (score: 1.0000)" in out
    assert "[d.txt#1]" not in out


def test_search_command_caps_top_k_at_available_chunks(tmp_path, capsys):
    write(tmp_path / "a.txt", "one two")
    write(tmp_path / "b.txt", "three four")
    fake = MappingEmbedder(
        {
            "one two": [1.0, 0.0],
            "three four": [0.0, 1.0],
            "a question?": [1.0, 0.0],
        }
    )

    exit_code = main(
        [
            "search",
            "a question?",
            "--path",
            str(tmp_path),
            "--top-k",
            "99",
        ],
        embedder=fake,
    )

    out = capsys.readouterr().out
    assert exit_code == 0
    assert out.count("(score:") == 2
    assert "[a.txt#1] (score:" in out
    assert "[b.txt#1] (score:" in out


def test_search_command_accepts_a_single_file(tmp_path, capsys):
    file = write(tmp_path / "notes.txt", "hello there world")
    fake = MappingEmbedder(
        {
            "hello there": [0.0, 1.0],
            "world": [1.0, 0.0],
            "a question?": [1.0, 0.0],
        }
    )

    exit_code = main(
        [
            "search",
            "a question?",
            "--path",
            str(file),
            "--chunk-words",
            "2",
            "--overlap-words",
            "0",
            "--top-k",
            "1",
        ],
        embedder=fake,
    )

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "[notes.txt#2] (score: 1.0000)\nworld\n" in out
    assert "[notes.txt#1]" not in out


def test_search_command_uses_examples_docs_by_default(monkeypatch, capsys):
    monkeypatch.chdir(repo_root())
    fake = KeywordEmbedder()

    exit_code = main(
        ["search", "How much sun do tomatoes need?"], embedder=fake
    )

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "[guides/growing-tomatoes.txt#1] (score: 1.0000)" in out
    assert "Tomatoes want warmth" in out
    assert out.index("[guides/growing-tomatoes.txt#1]") < out.index(
        "[guides/growing-tomatoes.txt#2]"
    )
    assert len(fake.calls[0]) == 16
    assert fake.calls[1] == ["How much sun do tomatoes need?"]


def test_search_command_blank_question_never_embeds(tmp_path, capsys):
    write(tmp_path / "a.txt", "one two")
    fake = MappingEmbedder({"one two": [1.0, 0.0]})

    exit_code = main(
        ["search", "   ", "--path", str(tmp_path)], embedder=fake
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "question must not be blank" in captured.err
    assert fake.calls == []


def test_search_command_non_positive_top_k_never_embeds(tmp_path, capsys):
    write(tmp_path / "a.txt", "one two")
    fake = MappingEmbedder({"one two": [1.0, 0.0]})

    for bad_value in ("0", "-1"):
        exit_code = main(
            [
                "search",
                "a question?",
                "--path",
                str(tmp_path),
                f"--top-k={bad_value}",
            ],
            embedder=fake,
        )
        captured = capsys.readouterr()
        assert exit_code == 1
        assert captured.out == ""
        assert "--top-k must be at least 1" in captured.err

    assert fake.calls == []


def test_search_command_missing_path_never_embeds(tmp_path, capsys):
    fake = MappingEmbedder({})

    exit_code = main(
        ["search", "a question?", "--path", str(tmp_path / "missing")],
        embedder=fake,
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "does not exist" in captured.err
    assert fake.calls == []


def test_search_command_bad_chunk_settings_never_embed(tmp_path, capsys):
    write(tmp_path / "a.txt", "one two three")
    fake = MappingEmbedder({})

    exit_code = main(
        [
            "search",
            "a question?",
            "--path",
            str(tmp_path),
            "--chunk-words",
            "2",
            "--overlap-words",
            "2",
        ],
        embedder=fake,
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "must be smaller than" in captured.err
    assert fake.calls == []


def test_search_command_zero_norm_question_is_a_readable_error(tmp_path, capsys):
    write(tmp_path / "a.txt", "one two")
    fake = MappingEmbedder(
        {"one two": [1.0, 0.0], "a question?": [0.0, 0.0]}
    )

    exit_code = main(
        ["search", "a question?", "--path", str(tmp_path)], embedder=fake
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "zero norm" in captured.err


def test_search_command_question_count_mismatch_prints_nothing(
    tmp_path, capsys
):
    write(tmp_path / "a.txt", "one two")

    class BadQueryEmbedder:
        def __init__(self):
            self.calls = []

        def embed(self, texts):
            texts = list(texts)
            self.calls.append(texts)
            if texts == ["a question?"]:
                return []
            return [[1.0, 0.0] for _ in texts]

    fake = BadQueryEmbedder()

    exit_code = main(
        ["search", "a question?", "--path", str(tmp_path)], embedder=fake
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert captured.err.startswith("Error:")
    assert "for the question, expected 1" in captured.err


def test_search_command_missing_numpy_is_a_readable_error(
    tmp_path, capsys, monkeypatch
):
    write(tmp_path / "a.txt", "one two")
    fake = MappingEmbedder(
        {"one two": [1.0, 0.0], "a question?": [1.0, 0.0]}
    )
    block_numpy(monkeypatch)

    exit_code = main(
        ["search", "a question?", "--path", str(tmp_path)], embedder=fake
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "Error:" in captured.err
    assert "not installed" in captured.err
    assert 'pip install -e ".[embeddings]"' in captured.err
    assert "Traceback" not in captured.err
    assert fake.calls == []


def test_search_command_missing_dependency_is_a_readable_error(
    tmp_path, capsys, monkeypatch
):
    write(tmp_path / "a.txt", "one two")
    block_sentence_transformers(monkeypatch)

    exit_code = main(
        ["search", "a question?", "--path", str(tmp_path)]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "Error:" in captured.err
    assert "not installed" in captured.err
    assert 'pip install -e ".[embeddings]"' in captured.err


def test_chunk_command_works_without_numpy_or_sentence_transformers(tmp_path):
    file = write(tmp_path / "notes.txt", "hello there world")
    script = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {str(repo_root())!r})

        class Blocker:
            def find_spec(self, fullname, path=None, target=None):
                root = fullname.split(".")[0]
                if root in ("numpy", "sentence_transformers"):
                    raise ModuleNotFoundError(
                        "No module named '" + root + "'", name=root
                    )
                return None

        sys.meta_path.insert(0, Blocker())
        for name in list(sys.modules):
            if name.split(".")[0] in ("numpy", "sentence_transformers"):
                del sys.modules[name]

        from rag_bot.cli import main

        raise SystemExit(main(["chunk", {str(file)!r}]))
        """
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "[notes.txt#1]\nhello there world\n" in result.stdout
    assert "Traceback" not in result.stderr


class FakeGenerator:
    """Fake answer generator: records its input, returns or raises."""

    def __init__(self, generated=None, exc=None):
        self.calls = []
        self._generated = generated
        self._exc = exc

    def generate(self, question, sources):
        self.calls.append((question, [source.id for source in sources]))
        if self._exc is not None:
            raise self._exc
        return self._generated


ASK_QUESTION = "How much sun do tomatoes need?"
ASK_TOMATO_TEXT = "Tomatoes want at least six hours of sun."
ASK_LIBRARY_TEXT = "The library opens early on weekdays."


def ask_embedder():
    return MappingEmbedder(
        {
            ASK_TOMATO_TEXT: [1.0, 0.0],
            ASK_LIBRARY_TEXT: [0.0, 1.0],
            ASK_QUESTION: [1.0, 0.0],
        }
    )


def write_ask_docs(tmp_path):
    write(tmp_path / "a.txt", ASK_TOMATO_TEXT)
    write(tmp_path / "b.txt", ASK_LIBRARY_TEXT)


def test_ask_command_prints_answer_with_citations(tmp_path, capsys):
    write_ask_docs(tmp_path)
    fake_embedder = ask_embedder()
    fake_generator = FakeGenerator(
        generated=GeneratedAnswer(
            answer="Tomatoes need at least six hours of sun.",
            cited_ids=("a.txt#1",),
            unsupported=False,
        )
    )

    exit_code = main(
        [
            "ask",
            ASK_QUESTION,
            "--path",
            str(tmp_path),
            "--top-k",
            "2",
        ],
        embedder=fake_embedder,
        generator=fake_generator,
    )

    out = capsys.readouterr().out
    assert exit_code == 0
    assert out == (
        "Tomatoes need at least six hours of sun.\n"
        "\n"
        "Citations: [a.txt#1]\n"
    )
    assert fake_generator.calls == [
        (ASK_QUESTION, ["a.txt#1", "b.txt#1"])
    ]


def test_ask_command_abstains_when_sources_do_not_support_an_answer(
    tmp_path, capsys
):
    write_ask_docs(tmp_path)
    fake_generator = FakeGenerator(
        generated=GeneratedAnswer(
            answer="", cited_ids=(), unsupported=True
        )
    )

    exit_code = main(
        ["ask", ASK_QUESTION, "--path", str(tmp_path)],
        embedder=ask_embedder(),
        generator=fake_generator,
    )

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "do not support an answer" in out
    assert "Sources checked: [a.txt#1], [b.txt#1]" in out
    assert "Citations:" not in out


def test_ask_command_invented_citation_is_never_printed_as_grounded(
    tmp_path, capsys
):
    write_ask_docs(tmp_path)
    fake_generator = FakeGenerator(
        generated=GeneratedAnswer(
            answer="Tomatoes need sun.",
            cited_ids=("missing.txt#9",),
            unsupported=False,
        )
    )

    exit_code = main(
        ["ask", ASK_QUESTION, "--path", str(tmp_path)],
        embedder=ask_embedder(),
        generator=fake_generator,
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "not one of the retrieved" in captured.err


def test_ask_command_inline_citation_marker_is_never_printed(
    tmp_path, capsys
):
    write_ask_docs(tmp_path)
    fake_generator = FakeGenerator(
        generated=GeneratedAnswer(
            answer="Tomatoes need sun [a.txt#1].",
            cited_ids=("a.txt#1",),
            unsupported=False,
        )
    )

    exit_code = main(
        ["ask", ASK_QUESTION, "--path", str(tmp_path)],
        embedder=ask_embedder(),
        generator=fake_generator,
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "citation markers" in captured.err


def test_ask_command_answer_without_citations_is_an_error(
    tmp_path, capsys
):
    write_ask_docs(tmp_path)
    fake_generator = FakeGenerator(
        generated=GeneratedAnswer(
            answer="Tomatoes need sun.", cited_ids=(), unsupported=False
        )
    )

    exit_code = main(
        ["ask", ASK_QUESTION, "--path", str(tmp_path)],
        embedder=ask_embedder(),
        generator=fake_generator,
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "without any citations" in captured.err


def test_ask_command_generator_failure_is_a_clean_error(tmp_path, capsys):
    write_ask_docs(tmp_path)
    fake_generator = FakeGenerator(
        exc=GenerationError(
            "could not reach Ollama at http://127.0.0.1:11434. "
            "Is Ollama installed and running?"
        )
    )

    exit_code = main(
        ["ask", ASK_QUESTION, "--path", str(tmp_path)],
        embedder=ask_embedder(),
        generator=fake_generator,
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "Error:" in captured.err
    assert "could not reach Ollama" in captured.err
    assert "Traceback" not in captured.err


def test_ask_command_unexpected_generator_failure_is_a_clean_error(
    tmp_path, capsys
):
    write_ask_docs(tmp_path)
    fake_generator = FakeGenerator(exc=RuntimeError("kaput"))

    exit_code = main(
        ["ask", ASK_QUESTION, "--path", str(tmp_path)],
        embedder=ask_embedder(),
        generator=fake_generator,
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "answer model failed" in captured.err
    assert "kaput" in captured.err
    assert "Traceback" not in captured.err


def test_ask_command_passes_the_model_option_to_the_generator(
    tmp_path, capsys, monkeypatch
):
    write_ask_docs(tmp_path)
    captured = {}
    fake_generator = FakeGenerator(
        generated=GeneratedAnswer(
            answer="Tomatoes need sun.",
            cited_ids=("a.txt#1",),
            unsupported=False,
        )
    )

    def make_generator(model=None):
        captured["model"] = model
        return fake_generator

    monkeypatch.setattr("rag_bot.cli.OllamaGenerator", make_generator)

    exit_code = main(
        [
            "ask",
            ASK_QUESTION,
            "--path",
            str(tmp_path),
            "--model",
            "qwen2.5:1.5b",
        ],
        embedder=ask_embedder(),
    )

    assert exit_code == 0
    assert captured["model"] == "qwen2.5:1.5b"


def test_ask_command_uses_examples_docs_by_default(monkeypatch, capsys):
    monkeypatch.chdir(repo_root())
    fake_generator = FakeGenerator(
        generated=GeneratedAnswer(
            answer="Tomatoes need as much sun as you can give them.",
            cited_ids=("guides/growing-tomatoes.txt#1",),
            unsupported=False,
        )
    )

    exit_code = main(
        ["ask", ASK_QUESTION],
        embedder=KeywordEmbedder(),
        generator=fake_generator,
    )

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "Citations: [guides/growing-tomatoes.txt#1]" in out
    assert fake_generator.calls[0][0] == ASK_QUESTION
    assert fake_generator.calls[0][1][0] == "guides/growing-tomatoes.txt#1"
    assert len(fake_generator.calls[0][1]) == 3


def test_ask_command_blank_question_never_retrieves_or_generates(
    tmp_path, capsys
):
    write_ask_docs(tmp_path)
    fake_embedder = ask_embedder()
    fake_generator = FakeGenerator()

    exit_code = main(
        ["ask", "   ", "--path", str(tmp_path)],
        embedder=fake_embedder,
        generator=fake_generator,
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "question must not be blank" in captured.err
    assert fake_embedder.calls == []
    assert fake_generator.calls == []


def test_ask_command_non_positive_top_k_never_retrieves_or_generates(
    tmp_path, capsys
):
    write_ask_docs(tmp_path)
    fake_embedder = ask_embedder()
    fake_generator = FakeGenerator()

    for bad_value in ("0", "-1"):
        exit_code = main(
            [
                "ask",
                ASK_QUESTION,
                "--path",
                str(tmp_path),
                f"--top-k={bad_value}",
            ],
            embedder=fake_embedder,
            generator=fake_generator,
        )
        captured = capsys.readouterr()
        assert exit_code == 1
        assert captured.out == ""
        assert "--top-k must be at least 1" in captured.err

    assert fake_embedder.calls == []
    assert fake_generator.calls == []
