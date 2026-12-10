"""RAG bot: load local text files and split them into small chunks."""

from rag_bot.chunker import Chunk, chunk_documents, chunk_text
from rag_bot.loader import Document, LoadError, load_documents

__all__ = [
    "Chunk",
    "Document",
    "LoadError",
    "__version__",
    "chunk_documents",
    "chunk_text",
    "load_documents",
]

__version__ = "0.1.0"
