
import logging
from typing import Any

from app.services.embedding import EmbeddingService, get_embedding_service
from app.services.vector_store import VectorStoreService

logger = logging.getLogger(__name__)


class RetrievalService:
    """Retrieves relevant document chunks for a user query."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        vector_store: VectorStoreService | None = None,
    ) -> None:
        self.embedding_service = (
            embedding_service or get_embedding_service()
        )
        self.vector_store = vector_store or VectorStoreService()

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        document_id: str | None = None,
        min_similarity: float | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant passages using cosine similarity."""

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if min_similarity is not None and not -1.0 <= min_similarity <= 1.0:
            raise ValueError("min_similarity must be between -1 and 1.")

        query_embedding = self.embedding_service.embed_query(query.strip())

        where = (
            {"document_id": document_id}
            if document_id
            else None
        )

        matches = self.vector_store.similarity_search(
            query_embedding=query_embedding,
            top_k=top_k,
            where=where,
        )

        results: list[dict[str, Any]] = []

        for match in matches:
            distance = match["distance"]

            # ChromaDB cosine distance = 1 - cosine similarity.
            similarity = 1.0 - distance

            if (
                min_similarity is not None
                and similarity < min_similarity
            ):
                continue

            results.append(
                {
                    "id": match["id"],
                    "content": match["content"],
                    "metadata": match["metadata"],
                    "distance": distance,
                    "similarity": similarity,
                }
            )

        logger.info(
            "Retrieved %d relevant chunks for query",
            len(results),
        )

        return results
