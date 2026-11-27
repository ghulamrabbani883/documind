
import pytest

from app.services.retrieval import RetrievalService


class FakeEmbeddingService:
    def embed_query(self, query):
        return [1.0, 0.0, 0.0]


class FakeVectorStore:
    def __init__(self):
        self.last_query = None
        self.last_top_k = None
        self.last_where = None

    def similarity_search(
        self,
        query_embedding,
        top_k=5,
        where=None,
    ):
        self.last_query = query_embedding
        self.last_top_k = top_k
        self.last_where = where

        matches = [
            {
                "id": "doc-123_0",
                "content": "RAG combines retrieval and generation.",
                "metadata": {
                    "source": "rag.pdf",
                    "document_id": "doc-123",
                    "page": 1,
                },
                "distance": 0.1,
            },
            {
                "id": "doc-123_1",
                "content": "Vector databases support semantic search.",
                "metadata": {
                    "source": "rag.pdf",
                    "document_id": "doc-123",
                    "page": 2,
                },
                "distance": 0.4,
            },
        ]

        return matches[:top_k]


@pytest.fixture
def retrieval_service():
    vector_store = FakeVectorStore()

    service = RetrievalService(
        embedding_service=FakeEmbeddingService(),
        vector_store=vector_store,
    )

    return service, vector_store


def test_retrieve_returns_relevant_chunks(retrieval_service):
    service, _ = retrieval_service

    results = service.retrieve("What is RAG?")

    assert len(results) == 2
    assert results[0]["content"].startswith("RAG combines")


def test_retrieval_calculates_similarity(retrieval_service):
    service, _ = retrieval_service

    results = service.retrieve("What is RAG?")

    assert results[0]["similarity"] == pytest.approx(0.9)
    assert results[1]["similarity"] == pytest.approx(0.6)


def test_retrieval_preserves_source_metadata(retrieval_service):
    service, _ = retrieval_service

    results = service.retrieve("What is RAG?")

    assert results[0]["metadata"]["source"] == "rag.pdf"
    assert results[0]["metadata"]["page"] == 1


def test_retrieval_respects_top_k(retrieval_service):
    service, vector_store = retrieval_service

    service.retrieve("What is RAG?", top_k=1)

    assert vector_store.last_top_k == 1


def test_retrieval_filters_by_document(retrieval_service):
    service, vector_store = retrieval_service

    service.retrieve(
        "What is RAG?",
        document_id="doc-123",
    )

    assert vector_store.last_where == {
        "document_id": "doc-123"
    }


def test_retrieval_applies_similarity_threshold(retrieval_service):
    service, _ = retrieval_service

    results = service.retrieve(
        "What is RAG?",
        min_similarity=0.8,
    )

    assert len(results) == 1
    assert results[0]["similarity"] == pytest.approx(0.9)


def test_empty_query_raises_error(retrieval_service):
    service, _ = retrieval_service

    with pytest.raises(ValueError):
        service.retrieve(" ")


def test_invalid_top_k_raises_error(retrieval_service):
    service, _ = retrieval_service

    with pytest.raises(ValueError):
        service.retrieve("What is RAG?", top_k=0)


def test_invalid_similarity_threshold_raises_error(retrieval_service):
    service, _ = retrieval_service

    with pytest.raises(ValueError):
        service.retrieve(
            "What is RAG?",
            min_similarity=1.5,
        )
