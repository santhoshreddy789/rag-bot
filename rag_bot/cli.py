"""Command line interface for RAG bot."""

import argparse
import sys
from collections.abc import Sequence

from rag_bot.chunker import chunk_documents
from rag_bot.embedder import (
    EmbeddingError,
    SentenceTransformerEmbedder,
    TextEmbedder,
    embed_chunks,
)
from rag_bot.evaluator import (
    EvalError,
    EvalReport,
    evaluate,
    load_questions,
)
from rag_bot.generator import (
    DEFAULT_OLLAMA_MODEL,
    GenerationError,
    OllamaGenerator,
    TextGenerator,
    validate_generated_answer,
)
from rag_bot.loader import LoadError, load_documents
from rag_bot.retriever import RetrievalError, SearchResult, retrieve

PREVIEW_VALUES = 5
DEFAULT_SEARCH_PATH = "examples/docs"
DEFAULT_QUESTIONS_PATH = "examples/questions.json"


def _add_chunk_settings(subparser: argparse.ArgumentParser) -> None:
    """Add the chunk-size options shared by chunk, embed, search, ask, eval."""
    subparser.add_argument(
        "--chunk-words",
        type=int,
        default=40,
        help="Maximum words per chunk (default: 40).",
    )
    subparser.add_argument(
        "--overlap-words",
        type=int,
        default=5,
        help=(
            "Words repeated at the start of the next chunk "
            "(default: 5; must be smaller than --chunk-words)."
        ),
    )


def _add_chunk_options(subparser: argparse.ArgumentParser) -> None:
    """Add the path and chunk-size options shared by chunk and embed."""
    subparser.add_argument(
        "path",
        help="A .txt file, or a folder searched recursively for .txt files.",
    )
    _add_chunk_settings(subparser)


def _add_retrieval_options(subparser: argparse.ArgumentParser) -> None:
    """Add the question and corpus options shared by search and ask."""
    subparser.add_argument(
        "query",
        help='Question to ask, for example "How much sun do tomatoes need?"',
    )
    subparser.add_argument(
        "--path",
        default=DEFAULT_SEARCH_PATH,
        help=(
            "A .txt file, or a folder searched recursively for .txt files "
            "(default: examples/docs)."
        ),
    )
    _add_chunk_settings(subparser)
    subparser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Most chunks to retrieve (default: 3; must be at least 1).",
    )


def _format_embedded(embedded_id: str, vector: Sequence[float]) -> str:
    shown = ", ".join(f"{value:.4f}" for value in vector[:PREVIEW_VALUES])
    return (
        f"[{embedded_id}] ({len(vector)} values; "
        f"preview of first {min(PREVIEW_VALUES, len(vector))}: [{shown}])"
    )


def _format_search_result(result: SearchResult) -> str:
    score = 0.0 if result.score == 0 else result.score
    return f"[{result.id}] (score: {score:.4f})"


def _print_eval_report(report: EvalReport) -> None:
    print(
        f"Hit rate at k={report.top_k}: {report.hits}/{report.total} "
        f"({report.percentage:.1f}%)"
    )
    print("This measures retrieval only; it does not measure answer quality.")
    misses = [outcome for outcome in report.outcomes if not outcome.hit]
    if not misses:
        print("Misses: none.")
        return
    print(f"Misses ({len(misses)}):")
    for miss in misses:
        print(f"- {miss.question}")
        print(f"  Expected: {', '.join(miss.expected_sources)}")
        returned = ", ".join(f"[{returned_id}]" for returned_id in miss.returned_ids)
        print(f"  Returned: {returned or '(none)'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-bot",
        description=(
            "Learn RAG step by step, from document chunks to embeddings, "
            "search, cited answers, and retrieval evaluation."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    chunk = subparsers.add_parser(
        "chunk",
        help="Load .txt files and print them as numbered chunks.",
        description=(
            "Load a .txt file or a folder of .txt files and print each "
            "chunk with its stable ID, for example notes.txt#2."
        ),
    )
    _add_chunk_options(chunk)

    embed = subparsers.add_parser(
        "embed",
        help="Load, chunk, and embed .txt files; print a vector preview per chunk.",
        description=(
            "Load a .txt file or a folder of .txt files, split it into "
            "chunks, embed each chunk with a small local model, and print "
            "each chunk's stable ID with its vector length and a short "
            "preview. The preview is the first few values only, not the "
            "full vector."
        ),
    )
    _add_chunk_options(embed)

    search = subparsers.add_parser(
        "search",
        help="Embed a question and print the best-matching chunks with scores.",
        description=(
            "Load a .txt file or a folder of .txt files (default: "
            "examples/docs), split it into chunks, embed the chunks and "
            "your question with the same local model, and print the "
            "best-matching chunks first with each chunk's stable ID, "
            "its cosine score, and its text. Nothing is stored."
        ),
    )
    _add_retrieval_options(search)

    ask = subparsers.add_parser(
        "ask",
        help="Retrieve chunks, then answer with citations from a local model.",
        description=(
            "Load a .txt file or a folder of .txt files (default: "
            "examples/docs), split it into chunks, retrieve the "
            "best-matching chunks for your question, and send only "
            "those chunks to a local Ollama model. The model is "
            "instructed to answer only from that text, list the chunk "
            "IDs it used separately, and abstain when the text does "
            "not support an answer. Citations are checked locally "
            "against the retrieved chunks before the answer is "
            "printed."
        ),
    )
    _add_retrieval_options(ask)
    ask.add_argument(
        "--model",
        default=DEFAULT_OLLAMA_MODEL,
        help=(
            "Locally pulled Ollama model to answer with "
            f"(default: {DEFAULT_OLLAMA_MODEL})."
        ),
    )

    evaluate_parser = subparsers.add_parser(
        "eval",
        help="Measure retrieval hit rate at k on labeled questions.",
        description=(
            "Load a corpus (default: examples/docs) and a JSON file of "
            "labeled questions (default: examples/questions.json). Each "
            "question names the document path(s), relative to the corpus "
            "folder, that should answer it. The corpus is embedded once, "
            "each question is searched with the same model, and a hit "
            "means any expected document appears among the first k "
            "chunks. The denominator is the number of questions: each "
            "question counts at most once, however many expected matches "
            "the results contain. Only retrieval is measured, not "
            "answer quality. No Ollama model is needed."
        ),
    )
    evaluate_parser.add_argument(
        "--questions",
        default=DEFAULT_QUESTIONS_PATH,
        help=(
            "JSON file of labeled questions "
            "(default: examples/questions.json)."
        ),
    )
    evaluate_parser.add_argument(
        "--path",
        default=DEFAULT_SEARCH_PATH,
        help=(
            "A .txt file, or a folder searched recursively for .txt files "
            "(default: examples/docs)."
        ),
    )
    _add_chunk_settings(evaluate_parser)
    evaluate_parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Results checked per question (default: 3; must be at least 1).",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    embedder: TextEmbedder | None = None,
    generator: TextGenerator | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "eval" and args.top_k < 1:
        print(
            f"Error: --top-k must be at least 1, got {args.top_k}.",
            file=sys.stderr,
        )
        return 1
    if args.command in ("search", "ask"):
        if not args.query.strip():
            print("Error: question must not be blank.", file=sys.stderr)
            return 1
        if args.top_k < 1:
            print(
                f"Error: --top-k must be at least 1, got {args.top_k}.",
                file=sys.stderr,
            )
            return 1
    try:
        documents = load_documents(args.path)
        chunks = chunk_documents(
            documents,
            chunk_words=args.chunk_words,
            overlap_words=args.overlap_words,
        )
    except (LoadError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not chunks:
        print(f"Error: no chunks could be made from {args.path}.", file=sys.stderr)
        return 1

    if args.command == "chunk":
        for chunk in chunks:
            print(f"[{chunk.id}]")
            print(chunk.text)
            print()
        return 0

    if embedder is not None:
        active_embedder = embedder
    else:
        active_embedder = SentenceTransformerEmbedder()

    if args.command == "eval":
        try:
            labeled_questions = load_questions(args.questions)
            report = evaluate(
                chunks,
                labeled_questions,
                active_embedder,
                top_k=args.top_k,
            )
        except (EvalError, EmbeddingError, RetrievalError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        _print_eval_report(report)
        return 0

    if args.command in ("search", "ask"):
        try:
            results = retrieve(
                chunks,
                args.query,
                active_embedder,
                top_k=args.top_k,
            )
        except (EmbeddingError, RetrievalError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        if args.command == "search":
            for result in results:
                print(_format_search_result(result))
                print(result.chunk.text)
                print()
            return 0

        try:
            active_generator = (
                generator
                if generator is not None
                else OllamaGenerator(model=args.model)
            )
            generated = active_generator.generate(args.query, results)
            answer = validate_generated_answer(generated, results)
        except GenerationError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        except Exception as exc:
            detail = str(exc).strip().rstrip(".") or type(exc).__name__
            print(f"Error: answer model failed: {detail}.", file=sys.stderr)
            return 1

        if answer.unsupported:
            print(
                "The retrieved sources do not support an answer "
                "to this question."
            )
            checked = ", ".join(f"[{result.id}]" for result in results)
            print(f"Sources checked: {checked}")
            return 0
        print(answer.answer)
        print()
        citations = ", ".join(f"[{cited_id}]" for cited_id in answer.cited_ids)
        print(f"Citations: {citations}")
        return 0

    try:
        embedded_chunks = embed_chunks(chunks, active_embedder)
    except EmbeddingError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    for embedded in embedded_chunks:
        print(_format_embedded(embedded.id, embedded.vector))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
