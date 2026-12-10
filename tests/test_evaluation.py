import json
import sys
from pathlib import Path

import pytest

from rag_bot.chunker import Chunk
from rag_bot.cli import build_parser, main
from rag_bot.embedder import EmbeddingError
from rag_bot.evaluator import (
    EvalError,
    LabeledQuestion,
    evaluate,
    load_questions,
    validate_labels,
)
from rag_bot.loader import load_documents
from rag_bot.retriever import RetrievalError

REPO_ROOT = Path(__file__).resolve().parent.parent


class MappingEmbedder:
    """Fake embedder returning the vector mapped to each exact text."""

    def __init__(self, mapping):
        self.calls = []
        self._mapping = mapping

    def embed(self, texts):
        texts = list(texts)
        self.calls.append(texts)
        return [list(self._mapping[text]) for text in texts]


def sample_chunks():
    return [
        Chunk(source="a.txt", chunk_number=1, text="alpha chunk one"),
        Chunk(source="a.txt", chunk_number=2, text="alpha chunk two"),
        Chunk(source="b.txt", chunk_number=1, text="beta chunk one"),
        Chunk(source="b.txt", chunk_number=2, text="beta chunk two"),
    ]


def sample_mapping():
    return {
        "alpha chunk one": [1.0, 0.0],
        "alpha chunk two": [1.0, -0.5],
        "beta chunk one": [0.0, 1.0],
        "beta chunk two": [0.0, 0.9],
        "which chunk is alpha?": [1.0, 0.0],
        "which chunk is beta?": [0.0, 1.0],
        "which chunk is diagonal?": [1.0, 1.0],
    }


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def write_questions(path, payload):
    return write(path, json.dumps(payload))


# --- evaluate: hit, miss, denominator -------------------------------------


def test_evaluate_counts_hit_when_expected_document_is_in_top_k():
    fake = MappingEmbedder(sample_mapping())
    questions = [LabeledQuestion("which chunk is alpha?", ("a.txt",))]

    report = evaluate(sample_chunks(), questions, fake, top_k=2)

    assert report.total == 1
    assert report.hits == 1
    assert report.percentage == 100.0
    assert report.outcomes[0].hit is True
    assert report.outcomes[0].returned_ids == ("a.txt#1", "a.txt#2")


def test_evaluate_counts_miss_and_records_returned_ids():
    fake = MappingEmbedder(sample_mapping())
    questions = [LabeledQuestion("which chunk is alpha?", ("b.txt",))]

    report = evaluate(sample_chunks(), questions, fake, top_k=1)

    assert report.total == 1
    assert report.hits == 0
    assert report.percentage == 0.0
    assert report.outcomes[0].hit is False
    assert report.outcomes[0].returned_ids == ("a.txt#1",)
    assert report.outcomes[0].expected_sources == ("b.txt",)


def test_evaluate_multiple_expected_matches_count_once_per_question():
    # The diagonal question returns one chunk from each expected
    # document in its top 2, but the denominator is questions, so it
    # is still exactly one hit. The beta question misses at k=2.
    fake = MappingEmbedder(sample_mapping())
    questions = [
        LabeledQuestion("which chunk is diagonal?", ("a.txt", "b.txt")),
        LabeledQuestion("which chunk is beta?", ("a.txt",)),
    ]

    report = evaluate(sample_chunks(), questions, fake, top_k=2)

    assert report.total == 2
    assert report.hits == 1
    assert report.percentage == 50.0
    assert [outcome.hit for outcome in report.outcomes] == [True, False]
    assert report.outcomes[0].returned_ids == ("a.txt#1", "b.txt#1")


def test_evaluate_embeds_corpus_once_and_questions_in_one_batch():
    fake = MappingEmbedder(sample_mapping())
    questions = [
        LabeledQuestion("which chunk is alpha?", ("a.txt",)),
        LabeledQuestion("which chunk is beta?", ("b.txt",)),
    ]

    evaluate(sample_chunks(), questions, fake, top_k=2)

    chunk_texts = [
        "alpha chunk one",
        "alpha chunk two",
        "beta chunk one",
        "beta chunk two",
    ]
    assert fake.calls == [
        chunk_texts,
        ["which chunk is alpha?", "which chunk is beta?"],
    ]
    # No later call re-embeds any corpus chunk text.
    later_texts = [text for call in fake.calls[1:] for text in call]
    assert all(text not in chunk_texts for text in later_texts)


def test_evaluate_preserves_dataset_order():
    fake = MappingEmbedder(sample_mapping())
    questions = [
        LabeledQuestion("which chunk is beta?", ("b.txt",)),
        LabeledQuestion("which chunk is alpha?", ("a.txt",)),
    ]

    report = evaluate(sample_chunks(), questions, fake, top_k=1)

    assert [outcome.question for outcome in report.outcomes] == [
        "which chunk is beta?",
        "which chunk is alpha?",
    ]
    assert report.hits == 2


@pytest.mark.parametrize("top_k", [0, -1])
def test_evaluate_rejects_nonpositive_top_k_without_calling_embedder(top_k):
    fake = MappingEmbedder(sample_mapping())

    with pytest.raises(EvalError, match="top_k must be at least 1"):
        evaluate(
            sample_chunks(),
            [LabeledQuestion("which chunk is alpha?", ("a.txt",))],
            fake,
            top_k=top_k,
        )

    assert fake.calls == []


def test_evaluate_rejects_label_outside_corpus_without_calling_embedder():
    fake = MappingEmbedder(sample_mapping())

    with pytest.raises(EvalError, match="not found in the corpus"):
        evaluate(
            sample_chunks(),
            [LabeledQuestion("which chunk is alpha?", ("missing.txt",))],
            fake,
        )

    assert fake.calls == []


def test_evaluate_rejects_blank_question_without_calling_embedder():
    fake = MappingEmbedder(sample_mapping())

    with pytest.raises(EvalError, match="must not be blank"):
        evaluate(sample_chunks(), [LabeledQuestion("  ", ("a.txt",))], fake)

    assert fake.calls == []


def test_evaluate_propagates_question_embedding_failure():
    class ExplodingOnQuestions:
        def embed(self, texts):
            if list(texts) == ["which chunk is alpha?"]:
                raise RuntimeError("boom")
            return [[1.0, 0.0] for _ in texts]

    with pytest.raises(EmbeddingError, match="failed to embed the questions"):
        evaluate(
            sample_chunks(),
            [LabeledQuestion("which chunk is alpha?", ("a.txt",))],
            ExplodingOnQuestions(),
        )


def test_evaluate_rejects_wrong_number_of_question_vectors():
    class ShortEmbedder:
        def embed(self, texts):
            texts = list(texts)
            if len(texts) == 1:
                return []
            return [[1.0, 0.0] for _ in texts]

    with pytest.raises(EmbeddingError, match=r"for 1 questions, expected 1"):
        evaluate(
            sample_chunks(),
            [LabeledQuestion("which chunk is alpha?", ("a.txt",))],
            ShortEmbedder(),
        )


def test_evaluate_surfaces_zero_norm_question_as_retrieval_error():
    mapping = sample_mapping()
    mapping["which chunk is alpha?"] = [0.0, 0.0]

    with pytest.raises(RetrievalError, match="zero norm"):
        evaluate(
            sample_chunks(),
            [LabeledQuestion("which chunk is alpha?", ("a.txt",))],
            MappingEmbedder(mapping),
        )


# --- load_questions: malformed data ----------------------------------------


def test_load_questions_reads_stripped_questions_and_dedupes_labels(tmp_path):
    path = write_questions(
        tmp_path / "q.json",
        {
            "questions": [
                {
                    "question": "  which chunk is alpha?  ",
                    "expected_sources": [" a.txt ", "a.txt", "b.txt"],
                }
            ]
        },
    )

    questions = load_questions(path)

    assert questions == [
        LabeledQuestion("which chunk is alpha?", ("a.txt", "b.txt"))
    ]


def test_load_questions_missing_file_is_a_clear_error(tmp_path):
    with pytest.raises(EvalError, match="does not exist"):
        load_questions(tmp_path / "missing.json")


def test_load_questions_directory_is_a_clear_error(tmp_path):
    with pytest.raises(EvalError, match="not a file"):
        load_questions(tmp_path)


def test_load_questions_invalid_json_is_a_clear_error(tmp_path):
    path = write(tmp_path / "q.json", "{not json")

    with pytest.raises(EvalError, match="as JSON"):
        load_questions(path)


def test_load_questions_non_object_top_level_is_a_clear_error(tmp_path):
    path = write_questions(tmp_path / "q.json", [{"question": "q?"}])

    with pytest.raises(EvalError, match="must contain a JSON object"):
        load_questions(path)


def test_load_questions_missing_questions_key_is_a_clear_error(tmp_path):
    path = write_questions(tmp_path / "q.json", {"items": []})

    with pytest.raises(EvalError, match="unknown field"):
        load_questions(path)


def test_load_questions_questions_not_a_list_is_a_clear_error(tmp_path):
    path = write_questions(tmp_path / "q.json", {"questions": "nope"})

    with pytest.raises(EvalError, match="must be a list"):
        load_questions(path)


def test_load_questions_empty_list_is_a_clear_error(tmp_path):
    path = write_questions(tmp_path / "q.json", {"questions": []})

    with pytest.raises(EvalError, match="list is empty"):
        load_questions(path)


@pytest.mark.parametrize(
    "entry,message",
    [
        ("nope", "must be an object"),
        ({"expected_sources": ["a.txt"]}, "missing a 'question'"),
        ({"question": "  ", "expected_sources": ["a.txt"]}, "non-blank"),
        ({"question": 42, "expected_sources": ["a.txt"]}, "non-blank"),
        ({"question": "q?"}, "missing 'expected_sources'"),
        (
            {"question": "q?", "expected_sources": "a.txt"},
            "non-empty list",
        ),
        ({"question": "q?", "expected_sources": []}, "non-empty list"),
        (
            {"question": "q?", "expected_sources": ["  "]},
            "blank or non-string",
        ),
        (
            {"question": "q?", "expected_sources": [42]},
            "blank or non-string",
        ),
        (
            {"question": "q?", "expected_sources": ["a.txt"], "extra": 1},
            "unknown field",
        ),
    ],
)
def test_load_questions_malformed_entries_are_clear_errors(tmp_path, entry, message):
    path = write_questions(tmp_path / "q.json", {"questions": [entry]})

    with pytest.raises(EvalError, match=message):
        load_questions(path)


# --- validate_labels --------------------------------------------------------


def test_validate_labels_lists_every_missing_source_in_order():
    questions = [
        LabeledQuestion("q1?", ("a.txt", "gone.txt")),
        LabeledQuestion("q2?", ("also-gone.txt", "gone.txt")),
    ]

    with pytest.raises(EvalError) as excinfo:
        validate_labels(questions, ["a.txt", "b.txt"])

    message = str(excinfo.value)
    assert "gone.txt" in message
    assert "also-gone.txt" in message
    assert message.index("gone.txt") < message.index("also-gone.txt")
    assert "#chunk" in message


def test_validate_labels_accepts_corpus_documents():
    validate_labels(
        [LabeledQuestion("q?", ("a.txt", "b.txt"))], ["a.txt", "b.txt"]
    )


# --- bundled dataset --------------------------------------------------------


def test_bundled_questions_span_every_sample_document():
    documents = load_documents(REPO_ROOT / "examples" / "docs")
    questions = load_questions(REPO_ROOT / "examples" / "questions.json")

    corpus_sources = {document.source for document in documents}
    labeled_sources = {
        source for question in questions for source in question.expected_sources
    }

    assert labeled_sources == corpus_sources
    assert len(questions) >= 3
    assert all(question.question.strip() for question in questions)


# --- CLI --------------------------------------------------------------------


def cli_corpus(tmp_path):
    write(tmp_path / "a.txt", "alpha chunk one")
    write(tmp_path / "b.txt", "beta chunk one")
    return tmp_path


def cli_mapping():
    return {
        "alpha chunk one": [1.0, 0.0],
        "beta chunk one": [0.0, 1.0],
        "which chunk is alpha?": [1.0, 0.0],
    }


def test_eval_parser_defaults_match_bundled_corpus_and_k():
    args = build_parser().parse_args(["eval"])

    assert args.command == "eval"
    assert args.path == "examples/docs"
    assert args.questions == "examples/questions.json"
    assert args.top_k == 3


def test_eval_command_reports_hit_rate_and_miss_details(tmp_path, capsys):
    corpus = cli_corpus(tmp_path)
    questions = write_questions(
        tmp_path / "questions.json",
        {
            "questions": [
                {
                    "question": "which chunk is alpha?",
                    "expected_sources": ["a.txt"],
                },
                {
                    "question": "which chunk is alpha?",
                    "expected_sources": ["b.txt"],
                },
            ]
        },
    )
    fake = MappingEmbedder(cli_mapping())

    exit_code = main(
        [
            "eval",
            "--path",
            str(corpus),
            "--questions",
            str(questions),
            "--top-k",
            "1",
        ],
        embedder=fake,
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Hit rate at k=1: 1/2 (50.0%)" in captured.out
    assert "does not measure answer quality" in captured.out
    assert "Misses (1):" in captured.out
    assert "- which chunk is alpha?" in captured.out
    assert "  Expected: b.txt" in captured.out
    assert "  Returned: [a.txt#1]" in captured.out
    assert captured.err == ""
    # Corpus embedded once, then both questions in one batch.
    assert fake.calls == [
        ["alpha chunk one", "beta chunk one"],
        ["which chunk is alpha?", "which chunk is alpha?"],
    ]


def test_eval_command_all_hits_prints_no_misses(tmp_path, capsys):
    corpus = cli_corpus(tmp_path)
    questions = write_questions(
        tmp_path / "questions.json",
        {
            "questions": [
                {
                    "question": "which chunk is alpha?",
                    "expected_sources": ["a.txt"],
                }
            ]
        },
    )

    exit_code = main(
        ["eval", "--path", str(corpus), "--questions", str(questions)],
        embedder=MappingEmbedder(cli_mapping()),
    )

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "Hit rate at k=3: 1/1 (100.0%)" in out
    assert "Misses: none." in out


def test_eval_command_output_is_deterministic(tmp_path, capsys):
    corpus = cli_corpus(tmp_path)
    questions = write_questions(
        tmp_path / "questions.json",
        {
            "questions": [
                {
                    "question": "which chunk is alpha?",
                    "expected_sources": ["b.txt"],
                }
            ]
        },
    )
    argv = ["eval", "--path", str(corpus), "--questions", str(questions)]

    first = main(argv, embedder=MappingEmbedder(cli_mapping()))
    first_out = capsys.readouterr().out
    second = main(argv, embedder=MappingEmbedder(cli_mapping()))
    second_out = capsys.readouterr().out

    assert first == second == 0
    assert first_out == second_out


def test_eval_command_nonpositive_top_k_is_a_readable_error(tmp_path, capsys):
    fake = MappingEmbedder(cli_mapping())

    exit_code = main(["eval", "--top-k", "0"], embedder=fake)

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "--top-k must be at least 1, got 0" in captured.err
    assert captured.out == ""
    assert fake.calls == []


def test_eval_command_missing_questions_file_is_a_readable_error(tmp_path, capsys):
    corpus = cli_corpus(tmp_path)
    fake = MappingEmbedder(cli_mapping())

    exit_code = main(
        [
            "eval",
            "--path",
            str(corpus),
            "--questions",
            str(tmp_path / "missing.json"),
        ],
        embedder=fake,
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "does not exist" in captured.err
    assert captured.out == ""
    assert fake.calls == []


def test_eval_command_label_outside_corpus_errors_without_partial_score(
    tmp_path, capsys
):
    corpus = cli_corpus(tmp_path)
    questions = write_questions(
        tmp_path / "questions.json",
        {
            "questions": [
                {
                    "question": "which chunk is alpha?",
                    "expected_sources": ["a.txt#1"],
                }
            ]
        },
    )
    fake = MappingEmbedder(cli_mapping())

    exit_code = main(
        ["eval", "--path", str(corpus), "--questions", str(questions)],
        embedder=fake,
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "not found in the corpus" in captured.err
    assert "a.txt#1" in captured.err
    assert captured.out == ""
    assert fake.calls == []


def test_eval_command_retrieval_failure_is_a_readable_error(tmp_path, capsys):
    corpus = cli_corpus(tmp_path)
    questions = write_questions(
        tmp_path / "questions.json",
        {
            "questions": [
                {
                    "question": "which chunk is alpha?",
                    "expected_sources": ["a.txt"],
                }
            ]
        },
    )
    mapping = cli_mapping()
    mapping["which chunk is alpha?"] = [0.0, 0.0]

    exit_code = main(
        ["eval", "--path", str(corpus), "--questions", str(questions)],
        embedder=MappingEmbedder(mapping),
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Error:" in captured.err
    assert "zero norm" in captured.err
    assert captured.out == ""


def test_eval_command_blank_question_in_file_is_a_readable_error(tmp_path, capsys):
    corpus = cli_corpus(tmp_path)
    questions = write_questions(
        tmp_path / "questions.json",
        {
            "questions": [
                {"question": "   ", "expected_sources": ["a.txt"]}
            ]
        },
    )
    fake = MappingEmbedder(cli_mapping())

    exit_code = main(
        ["eval", "--path", str(corpus), "--questions", str(questions)],
        embedder=fake,
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "non-blank" in captured.err
    assert captured.out == ""
    assert fake.calls == []


@pytest.fixture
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


def test_eval_command_missing_numpy_gives_neutral_install_hint(
    tmp_path, capsys, block_numpy
):
    corpus = cli_corpus(tmp_path)
    questions = write_questions(
        tmp_path / "questions.json",
        {
            "questions": [
                {
                    "question": "which chunk is alpha?",
                    "expected_sources": ["a.txt"],
                }
            ]
        },
    )
    fake = MappingEmbedder(cli_mapping())

    exit_code = main(
        ["eval", "--path", str(corpus), "--questions", str(questions)],
        embedder=fake,
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "search and eval cannot run" in captured.err
    assert "the search command cannot run" not in captured.err
    assert 'pip install -e ".[embeddings]"' in captured.err
    assert "Traceback" not in captured.err
    assert fake.calls == []
