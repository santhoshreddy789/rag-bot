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
from rag_bot.loader import LoadError, load_documents
from rag_bot.retriever import RetrievalError, SearchResult, retrieve

PREVIEW_VALUES = 5
DEFAULT_SEARCH_PATH = "examples/docs"


def _add_chunk_settings(subparser: argparse.ArgumentParser) -> None:
    """Add the chunk-size options shared by chunk, embed, and search."""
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


def _format_embedded(embedded_id: str, vector: Sequence[float]) -> str:
    shown = ", ".join(f"{value:.4f}" for value in vector[:PREVIEW_VALUES])
    return (
        f"[{embedded_id}] ({len(vector)} values; "
        f"preview of first {min(PREVIEW_VALUES, len(vector))}: [{shown}])"
    )


def _format_search_result(result: SearchResult) -> str:
    score = 0.0 if result.score == 0 else result.score
    return f"[{result.id}] (score: {score:.4f})"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-bot",
        description=(
            "Learn RAG step by step, from document chunks to embeddings "
            "and search."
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
    search.add_argument(
        "query",
        help='Question to search for, for example "How much sun do tomatoes need?"',
    )
    search.add_argument(
        "--path",
        default=DEFAULT_SEARCH_PATH,
        help=(
            "A .txt file, or a folder searched recursively for .txt files "
            "(default: examples/docs)."
        ),
    )
    _add_chunk_settings(search)
    search.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Most results to show (default: 3; must be at least 1).",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    embedder: TextEmbedder | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "search":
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

    if args.command == "search":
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
        for result in results:
            print(_format_search_result(result))
            print(result.chunk.text)
            print()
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
