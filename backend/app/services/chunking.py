
import logging
from collections import defaultdict

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings

logger = logging.getLogger(__name__)


class DocumentChunker:
    """Split extracted documents into smaller overlapping chunks."""

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        self.chunk_size = (
            chunk_size
            if chunk_size is not None
            else settings.CHUNK_SIZE
        )

        self.chunk_overlap = (
            chunk_overlap
            if chunk_overlap is not None
            else settings.CHUNK_OVERLAP
        )

        if self.chunk_size <= 0:
            raise ValueError("Chunk size must be greater than zero.")

        if self.chunk_overlap < 0:
            raise ValueError("Chunk overlap cannot be negative.")

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                "Chunk overlap must be smaller than chunk size."
            )

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
            length_function=len,
            is_separator_regex=False,
        )

    def split_documents(
        self,
        documents: list[Document],
    ) -> list[Document]:
        """
        Split documents and preserve their original metadata.

        Chunk indices are sequential within each document ID.
        PDF page metadata is preserved automatically.
        """
        if not documents:
            return []

        chunks = self.splitter.split_documents(documents)

        chunk_counters: dict[str, int] = defaultdict(int)

        for chunk in chunks:
            document_id = str(
                chunk.metadata.get("document_id", "unknown")
            )

            chunk.metadata["chunk_index"] = chunk_counters[document_id]
            chunk.metadata["chunk_size"] = len(chunk.page_content)

            chunk_counters[document_id] += 1

        logger.info(
            "Split %d source documents into %d chunks",
            len(documents),
            len(chunks),
        )

        return chunks


def chunk_documents(
    documents: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """Convenience function for document chunking."""
    chunker = DocumentChunker(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    return chunker.split_documents(documents)
