
import numpy as np
import pytest

import app.services.embedding as embedding_module
from app.services.embedding import EmbeddingService


class FakeEmbeddingModel:
    """Lightweight model for testing embedding service behavior."""

    def get_sentence_embedding_dimension(self):
        return 3

    def encode(self, texts, **kwargs):
        if isinstance(texts, str):
            return np.array([0.5, 0.5, 0.70710678])

        return np.array([
            [0.5, 0.5, 0.70710678]
            for _ in texts
        ])


@pytest.fixture
def embedding_service(monkeypatch):
    monkeypatch.setattr(
        embedding_module,
        "SentenceTransformer",
        lambda *args, **kwargs: FakeEmbeddingModel(),
    )

    return EmbeddingService(
        model_name="test-model",
        device="cpu",
    )


def test_embedding_model_dimension(embedding_service):
    assert embedding_service.dimension == 3


def test_embed_documents(embedding_service):
    embeddings = embedding_service.embed_documents(
        ["Machine learning", "Artificial intelligence"]
    )

    assert len(embeddings) == 2
    assert all(len(vector) == 3 for vector in embeddings)


def test_embed_query(embedding_service):
    embedding = embedding_service.embed_query(
        "What is machine learning?"
    )

    assert len(embedding) == 3


def test_empty_document_list_returns_empty_list(embedding_service):
    assert embedding_service.embed_documents([]) == []


def test_empty_document_text_raises_error(embedding_service):
    with pytest.raises(ValueError):
        embedding_service.embed_documents(["Valid text", "  "])


def test_empty_query_raises_error(embedding_service):
    with pytest.raises(ValueError):
        embedding_service.embed_query(" ")
