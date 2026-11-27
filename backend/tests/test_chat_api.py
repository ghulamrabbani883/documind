
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.main import app
from app.schemas.chat import ChatResponse, ChatSource

client = TestClient(app)


def create_mock_response() -> ChatResponse:
    return ChatResponse(
        question="How does RAG work?",
        answer="RAG retrieves relevant information [Source 1].",
        sources=[
            ChatSource(
                source_label="[Source 1]",
                document_id="doc123",
                filename="rag_guide.pdf",
                page=1,
                chunk_id="doc123_0",
                content="RAG retrieves relevant document passages.",
                similarity=0.85,
                distance=0.15,
            )
        ],
        retrieved_chunks=1,
    )


def test_chat_endpoint_success(monkeypatch):
    mock_pipeline = MagicMock()
    mock_pipeline.ask.return_value = create_mock_response()

    monkeypatch.setattr(
        "app.api.chat.get_rag_pipeline",
        lambda: mock_pipeline,
    )

    response = client.post(
        "/api/v1/chat",
        json={
            "question": "How does RAG work?",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["question"] == "How does RAG work?"
    assert data["answer"] == (
        "RAG retrieves relevant information [Source 1]."
    )
    assert data["retrieved_chunks"] == 1

    assert data["sources"][0]["filename"] == "rag_guide.pdf"
    assert data["sources"][0]["page"] == 1
    assert data["sources"][0]["similarity"] == 0.85

    mock_pipeline.ask.assert_called_once_with(
        question="How does RAG work?",
        top_k=None,
        document_id=None,
        min_similarity=None,
    )


def test_chat_endpoint_passes_custom_parameters(monkeypatch):
    mock_pipeline = MagicMock()
    mock_pipeline.ask.return_value = create_mock_response()

    monkeypatch.setattr(
        "app.api.chat.get_rag_pipeline",
        lambda: mock_pipeline,
    )

    response = client.post(
        "/api/v1/chat",
        json={
            "question": "Explain embeddings.",
            "top_k": 3,
            "document_id": "doc123",
            "min_similarity": 0.6,
        },
    )

    assert response.status_code == 200

    mock_pipeline.ask.assert_called_once_with(
        question="Explain embeddings.",
        top_k=3,
        document_id="doc123",
        min_similarity=0.6,
    )


def test_chat_endpoint_rejects_empty_question():
    response = client.post(
        "/api/v1/chat",
        json={"question": ""},
    )

    assert response.status_code == 422


def test_chat_endpoint_rejects_missing_question():
    response = client.post(
        "/api/v1/chat",
        json={},
    )

    assert response.status_code == 422


def test_chat_endpoint_rejects_invalid_top_k():
    response = client.post(
        "/api/v1/chat",
        json={
            "question": "Explain RAG.",
            "top_k": 0,
        },
    )

    assert response.status_code == 422


def test_chat_endpoint_rejects_invalid_similarity():
    response = client.post(
        "/api/v1/chat",
        json={
            "question": "Explain RAG.",
            "min_similarity": 2.0,
        },
    )

    assert response.status_code == 422


def test_chat_endpoint_handles_pipeline_validation_error(
    monkeypatch,
):
    mock_pipeline = MagicMock()
    mock_pipeline.ask.side_effect = ValueError(
        "Question cannot be empty."
    )

    monkeypatch.setattr(
        "app.api.chat.get_rag_pipeline",
        lambda: mock_pipeline,
    )

    response = client.post(
        "/api/v1/chat",
        json={"question": "   "},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Question cannot be empty."


def test_chat_endpoint_handles_internal_error(monkeypatch):
    mock_pipeline = MagicMock()
    mock_pipeline.ask.side_effect = RuntimeError(
        "Simulated Gemini failure."
    )

    monkeypatch.setattr(
        "app.api.chat.get_rag_pipeline",
        lambda: mock_pipeline,
    )

    response = client.post(
        "/api/v1/chat",
        json={"question": "Explain RAG."},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "An error occurred while generating your answer."
    )

