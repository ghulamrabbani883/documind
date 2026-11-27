
import logging
import re
from typing import Any

from app.core.config import settings
from app.schemas.chat import ChatResponse, ChatSource
from app.services.generation import (
    AnswerGenerator,
    get_answer_generator,
)
from app.services.retrieval import (
    RetrievalService,
)

logger = logging.getLogger(__name__)


class RAGPipeline:
    """Orchestrates document retrieval and grounded answer generation."""

    def __init__(
        self,
        retrieval_service: RetrievalService | None = None,
        answer_generator: AnswerGenerator | None = None,
    ) -> None:
        self.retrieval_service = (
            retrieval_service or RetrievalService()
        )

        self.answer_generator = (
            answer_generator or get_answer_generator()
        )

    @staticmethod
    def _build_sources(
        retrieved_chunks: list[dict[str, Any]],
    ) -> list[ChatSource]:
        """Convert retrieved chunks into structured source citations."""

        sources: list[ChatSource] = []

        for index, chunk in enumerate(retrieved_chunks, start=1):
            metadata = chunk.get("metadata") or {}

            sources.append(
                ChatSource(
                    source_label=f"[Source {index}]",
                    document_id=str(
                        metadata.get("document_id", "unknown")
                    ),
                    filename=str(
                        metadata.get("source", "Unknown source")
                    ),
                    page=metadata.get("page"),
                    chunk_id=str(chunk["id"]),
                    content=chunk["content"],
                    similarity=float(chunk["similarity"]),
                    distance=float(chunk["distance"]),
                )
            )

        return sources

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        document_id: str | None = None,
        min_similarity: float | None = None,
    ) -> ChatResponse:
        """Retrieve relevant context and generate a grounded answer."""

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        normalized_question = question.strip()
        inventory_match = re.search(
            r"\b(what|which)\b.*\b(documents?|files?)\b.*\b(uploaded|available|have)\b"
            r"|"
            r"\b(list|show)\b.*\b(documents?|files?)\b",
            normalized_question,
            re.IGNORECASE,
        )

        if inventory_match:
            vector_store = getattr(
                self.retrieval_service,
                "vector_store",
                None,
            )

            if vector_store is not None:
                documents = vector_store.list_documents()

                if not documents:
                    return ChatResponse(
                        question=normalized_question,
                        answer="There are no uploaded documents in the knowledge base.",
                        sources=[],
                        retrieved_chunks=0,
                    )

                names = [
                    str(document["filename"])
                    for document in documents
                ]
                answer = (
                    "I found "
                    f"{len(names)} uploaded document"
                    f"{'s' if len(names) != 1 else ''}: "
                    + ", ".join(names)
                    + "."
                )

                return ChatResponse(
                    question=normalized_question,
                    answer=answer,
                    sources=[],
                    retrieved_chunks=0,
                )

        if document_id is None:
            vector_store = getattr(
                self.retrieval_service,
                "vector_store",
                None,
            )

            if vector_store is not None:
                documents = vector_store.list_documents()
                question_lower = normalized_question.lower()
                matches = [
                    document
                    for document in documents
                    if str(document["filename"]).lower() in question_lower
                    or str(document["filename"])
                    .rsplit(".", 1)[0]
                    .lower()
                    in question_lower
                ]

                if len(matches) == 1:
                    document_id = str(matches[0]["document_id"])

        if re.search(r"\b(summarize|summary|summarise)\b", normalized_question, re.IGNORECASE):
            vector_store = getattr(
                self.retrieval_service,
                "vector_store",
                None,
            )

            if vector_store is not None:
                if document_id:
                    retrieved_chunks = vector_store.get_document_chunks(document_id)
                else:
                    retrieved_chunks = vector_store.get_all_chunks()

                retrieved_chunks = retrieved_chunks[:30]

                answer = self.answer_generator.generate_answer(
                    question=normalized_question,
                    retrieved_chunks=retrieved_chunks,
                )
                sources = self._build_sources(retrieved_chunks)

                return ChatResponse(
                    question=normalized_question,
                    answer=answer,
                    sources=sources,
                    retrieved_chunks=len(retrieved_chunks),
                )

        effective_top_k = (
            top_k if top_k is not None else settings.RAG_TOP_K
        )

        effective_min_similarity = (
            min_similarity
            if min_similarity is not None
            else settings.RAG_MIN_SIMILARITY
        )

        logger.info(
            "Starting RAG pipeline. top_k=%d, min_similarity=%.2f",
            effective_top_k,
            effective_min_similarity,
        )

        # Step 1: Retrieve relevant document chunks.
        retrieved_chunks = self.retrieval_service.retrieve(
            query=question.strip(),
            top_k=effective_top_k,
            document_id=document_id,
            min_similarity=effective_min_similarity,
        )

        logger.info(
            "Retrieved %d chunks for question.",
            len(retrieved_chunks),
        )

        # Step 2: Generate an answer using only retrieved context.
        # AnswerGenerator handles abstention when no context exists.
        answer = self.answer_generator.generate_answer(
            question=question.strip(),
            retrieved_chunks=retrieved_chunks,
        )

        # Step 3: Build source citations in the same order
        # used by AnswerGenerator when formatting its context.
        sources = self._build_sources(retrieved_chunks)

        logger.info(
            "RAG pipeline completed. Sources=%d",
            len(sources),
        )

        return ChatResponse(
            question=question.strip(),
            answer=answer,
            sources=sources,
            retrieved_chunks=len(retrieved_chunks),
        )


def get_rag_pipeline() -> RAGPipeline:
    """Create the RAG pipeline with default service dependencies."""
    return RAGPipeline()

