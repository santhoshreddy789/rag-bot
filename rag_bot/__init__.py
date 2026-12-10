"""RAG bot: load local text files, split them into chunks, embed, search, ask."""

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
from rag_bot.generator import (
    DEFAULT_OLLAMA_MODEL,
    GeneratedAnswer,
    GenerationError,
    OllamaGenerator,
    TextGenerator,
    validate_generated_answer,
)
from rag_bot.loader import Document, LoadError, load_documents
from rag_bot.retriever import RetrievalError, SearchResult, retrieve, search_chunks

__all__ = [
    "DEFAULT_DEVICE",
    "DEFAULT_MODEL_NAME",
    "DEFAULT_OLLAMA_MODEL",
    "Chunk",
    "Document",
    "EmbeddedChunk",
    "EmbeddingError",
    "GeneratedAnswer",
    "GenerationError",
    "LoadError",
    "OllamaGenerator",
    "RetrievalError",
    "SearchResult",
    "SentenceTransformerEmbedder",
    "TextEmbedder",
    "TextGenerator",
    "__version__",
    "chunk_documents",
    "chunk_text",
    "embed_chunks",
    "load_documents",
    "retrieve",
    "search_chunks",
    "validate_generated_answer",
]

__version__ = "0.1.0"
