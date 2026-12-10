"""Command line interface for RAG bot."""

import argparse
import sys
from collections.abc import Sequence

from rag_bot.chunker import chunk_documents
from rag_bot.loader import LoadError, load_documents


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-bot",
        description="Learn RAG step by step, starting with document chunks.",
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
    chunk.add_argument(
        "path",
        help="A .txt file, or a folder searched recursively for .txt files.",
    )
    chunk.add_argument(
        "--chunk-words",
        type=int,
        default=40,
        help="Maximum words per chunk (default: 40).",
    )
    chunk.add_argument(
        "--overlap-words",
        type=int,
        default=5,
        help=(
            "Words repeated at the start of the next chunk "
            "(default: 5; must be smaller than --chunk-words)."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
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

    for chunk in chunks:
        print(f"[{chunk.id}]")
        print(chunk.text)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
