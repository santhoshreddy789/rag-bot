"""RAG bot: load local text files, split them into chunks, and embed them."""

from rag_bot.chunker import Chunk, chunk_documents, chunk_text
from rag_bot.embedder import (
    DEFAULT_DEVICE,
    DEFAULT_MODEL_NAME,
    EmbeddedChunk,
    EmbeddingError,
    SentenceTransformerEmbedder,
    TextEmbedder,
    embed_chunks,
)
from rag_bot.loader import Document, LoadError, load_documents

__all__ = [
    "DEFAULT_DEVICE",
    "DEFAULT_MODEL_NAME",
    "Chunk",
    "Document",
    "EmbeddedChunk",
    "EmbeddingError",
    "LoadError",
    "SentenceTransformerEmbedder",
    "TextEmbedder",
    "__version__",
    "chunk_documents",
    "chunk_text",
    "embed_chunks",
    "load_documents",
]

__version__ = "0.1.0"
