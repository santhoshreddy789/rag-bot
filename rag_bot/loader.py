"""Load local ``.txt`` files as documents with stable source paths."""

from dataclasses import dataclass
from pathlib import Path


class LoadError(ValueError):
    """Raised when documents cannot be loaded from a path."""


@dataclass(frozen=True)
class Document:
    """One loaded text file.

    ``source`` is the path relative to the folder that was loaded
    (or just the file name for a single file), using ``/`` separators.
    Keeping it stable lets later steps cite where a chunk came from.
    """

    source: str
    text: str


def _is_text_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() == ".txt"


def _read_document(path: Path, source: str) -> Document:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise LoadError(
            f"could not read {source} as UTF-8 text ({exc.reason}). "
            "Please save the file as UTF-8 and try again."
        ) from exc
    except OSError as exc:
        raise LoadError(f"could not read {source}: {exc.strerror or exc}") from exc
    return Document(source=source, text=text)


def load_documents(path: str | Path) -> list[Document]:
    """Load every ``.txt`` file under ``path`` in sorted order.

    ``path`` may be a single ``.txt`` file or a folder; folders are
    searched recursively. Files with no visible text are skipped.
    Raises :class:`LoadError` with a readable message when the path
    does not exist, is not a ``.txt`` file, cannot be decoded as
    UTF-8, or contains no usable documents.
    """
    root = Path(path)
    if not root.exists():
        raise LoadError(f"path does not exist: {root}")

    documents: list[Document] = []
    if root.is_file():
        if root.suffix.lower() != ".txt":
            raise LoadError(f"expected a .txt file, got: {root}")
        documents.append(_read_document(root, root.name))
    elif root.is_dir():
        files = sorted(
            (p for p in root.rglob("*") if _is_text_file(p)),
            key=lambda p: p.relative_to(root).as_posix(),
        )
        documents = [
            _read_document(p, p.relative_to(root).as_posix()) for p in files
        ]
    else:
        raise LoadError(f"path is neither a file nor a folder: {root}")

    usable = [doc for doc in documents if doc.text.strip()]
    if not usable:
        raise LoadError(
            f"no usable documents found in {root}: "
            "no .txt files with text were found."
        )
    return usable
