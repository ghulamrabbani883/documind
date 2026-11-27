
import logging
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection
from langchain_core.documents import Document

from app.core.config import settings

logger = logging.getLogger(__name__)


class VectorStoreService:
    """Manages persistent document vectors using ChromaDB."""

    def __init__(
        self,
        persist_directory: str | None = None,
        collection_name: str | None = None,
    ) -> None:
        self.persist_directory = (
            persist_directory or settings.CHROMA_PERSIST_DIRECTORY
        )
        self.collection_name = (
            collection_name or settings.CHROMA_COLLECTION_NAME
        )

        self.client = chromadb.PersistentClient(
            path=self.persist_directory
        )

        self.collection = self._get_or_create_collection()

        logger.info(
            "Initialized ChromaDB collection '%s' at '%s'",
            self.collection_name,
            self.persist_directory,
        )

    def _get_or_create_collection(self) -> Collection:
        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _build_chunk_id(document: Document) -> str:
        document_id = document.metadata.get("document_id")
        chunk_index = document.metadata.get("chunk_index")

        if not document_id:
            raise ValueError("Document metadata must contain document_id.")

        if chunk_index is None:
            raise ValueError("Document metadata must contain chunk_index.")

        return f"{document_id}_{chunk_index}"

    @staticmethod
    def _prepare_metadata(document: Document) -> dict[str, Any]:
        metadata = {
            key: value
            for key, value in document.metadata.items()
            if value is not None
        }

        for key, value in metadata.items():
            if not isinstance(value, (str, int, float, bool)):
                raise ValueError(
                    f"Unsupported metadata value for '{key}': "
                    f"{type(value).__name__}. "
                    "ChromaDB metadata values must be scalar."
                )

        return metadata

    def add_documents(
        self,
        documents: list[Document],
        embeddings: list[list[float]],
    ) -> list[str]:
        """Store document chunks and their precomputed embeddings."""

        if not documents:
            return []

        if len(documents) != len(embeddings):
            raise ValueError(
                "The number of documents must match the number of embeddings."
            )

        if any(not document.page_content.strip() for document in documents):
            raise ValueError("Cannot store documents with empty content.")

        if any(not embedding for embedding in embeddings):
            raise ValueError("Cannot store empty embeddings.")

        embedding_dimensions = {len(embedding) for embedding in embeddings}

        if len(embedding_dimensions) != 1:
            raise ValueError(
                "All embeddings must have the same dimensions."
            )

        ids = [self._build_chunk_id(document) for document in documents]

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate chunk IDs found in the input.")

        metadatas = [
            self._prepare_metadata(document)
            for document in documents
        ]

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=[
                document.page_content for document in documents
            ],
            metadatas=metadatas,
        )

        logger.info(
            "Upserted %d chunks into collection '%s'",
            len(documents),
            self.collection_name,
        )

        return ids

    def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Find the most similar document chunks using cosine distance."""

        if not query_embedding:
            raise ValueError("Query embedding cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if self.collection.count() == 0:
            return []

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )

        matches: list[dict[str, Any]] = []

        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        for chunk_id, content, metadata, distance in zip(
            ids,
            documents,
            metadatas,
            distances,
        ):
            matches.append(
                {
                    "id": chunk_id,
                    "content": content,
                    "metadata": metadata,
                    "distance": distance,
                }
            )

        return matches

    def delete_document(self, document_id: str) -> int:
        """Delete all chunks belonging to one document."""

        if not document_id or not document_id.strip():
            raise ValueError("document_id cannot be empty.")

        existing = self.collection.get(
            where={"document_id": document_id},
            include=[],
        )

        ids = existing["ids"]

        if ids:
            self.collection.delete(ids=ids)

        logger.info(
            "Deleted %d chunks for document '%s'",
            len(ids),
            document_id,
        )

        return len(ids)

    def reset_collection(self) -> None:
        """Delete and recreate the entire vector collection."""

        self.client.delete_collection(
            name=self.collection_name
        )

        self.collection = self._get_or_create_collection()

        logger.warning(
            "Reset ChromaDB collection '%s'",
            self.collection_name,
        )

    def count(self) -> int:
        """Return the total number of stored chunks."""

        return self.collection.count()

    def list_documents(self) -> list[dict[str, Any]]:
        """Aggregate chunk metadata into one record per uploaded document."""

        if self.collection.count() == 0:
            return []

        records = self.collection.get(
            include=["metadatas"],
        )

        aggregated: dict[str, dict[str, Any]] = {}

        for metadata in records["metadatas"] or []:
            if not metadata:
                continue

            document_id = str(metadata.get("document_id", "")).strip()

            if not document_id:
                continue

            item = aggregated.setdefault(
                document_id,
                {
                    "document_id": document_id,
                    "filename": str(metadata.get("source", "Unknown")),
                    "file_type": str(metadata.get("file_type", "unknown")),
                    "chunk_count": 0,
                    "pages_extracted": metadata.get("pages_extracted"),
                    "character_count": metadata.get("character_count", 0),
                    "uploaded_at": metadata.get("uploaded_at"),
                },
            )

            item["chunk_count"] += 1

        return sorted(
            aggregated.values(),
            key=lambda item: (
                str(item["uploaded_at"] or ""),
                str(item["filename"]),
            ),
            reverse=True,
        )

    def get_document_chunks(
        self,
        document_id: str,
    ) -> list[dict[str, Any]]:
        """Get all stored chunks for a document."""

        if not document_id or not document_id.strip():
            raise ValueError("document_id cannot be empty.")

        records = self.collection.get(
            where={"document_id": document_id},
            include=["documents", "metadatas"],
        )

        chunks: list[dict[str, Any]] = []

        for chunk_id, content, metadata in zip(
            records["ids"],
            records["documents"] or [],
            records["metadatas"] or [],
        ):
            chunks.append(
                {
                    "id": chunk_id,
                    "content": content,
                    "metadata": metadata or {},
                    "distance": 0.0,
                    "similarity": 1.0,
                }
            )

        return chunks

    def get_all_chunks(self) -> list[dict[str, Any]]:
        """Get every stored chunk for inventory and summarization flows."""

        if self.collection.count() == 0:
            return []

        records = self.collection.get(
            include=["documents", "metadatas"],
        )

        chunks: list[dict[str, Any]] = []

        for chunk_id, content, metadata in zip(
            records["ids"],
            records["documents"] or [],
            records["metadatas"] or [],
        ):
            chunks.append(
                {
                    "id": chunk_id,
                    "content": content,
                    "metadata": metadata or {},
                    "distance": 0.0,
                    "similarity": 1.0,
                }
            )

        return chunks


