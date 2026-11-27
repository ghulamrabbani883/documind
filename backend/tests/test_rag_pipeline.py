
from unittest.mock import MagicMock

import pytest

from app.schemas.chat import ChatResponse
from app.services.generation import AnswerGenerator
from app.services.rag_pipeline import RAGPipeline


@pytest.fixture
def retrieved_chunks():
    return [
        {
            "id": "doc1_0",
            "content": "RAG retrieves relevant external knowledge.",
            "metadata": {
                "document_id": "doc1",
                "source": "rag_guide.pdf",
                "page": 1,
            },
            "distance": 0.25,
            "similarity": 0.75,
        },
        {
            "id": "doc2_0",
            "content": "Embeddings represent text as vectors.",
            "metadata": {
                "document_id": "doc2",
                "source": "embedding_guide.pdf",
                "page": 3,
            },
            "distance": 0.35,
            "similarity": 0.65,
        },
    ]


@pytest.fixture
def pipeline():
    retrieval = MagicMock()
    generator = MagicMock()

    generator.ABSTENTION_MESSAGE = (
        AnswerGenerator.ABSTENTION_MESSAGE
    )

    return RAGPipeline(
        retrieval_service=retrieval,
        answer_generator=generator,
    )


def test_successful_rag_pipeline(
    pipeline,
    retrieved_chunks,
):
    pipeline.retrieval_service.retrieve.return_value = (
        retrieved_chunks
    )

    pipeline.answer_generator.generate_answer.return_value = (
        "RAG retrieves relevant knowledge [Source 1]."
    )

    result = pipeline.ask(
        question="How does RAG work?",
        top_k=2,
        min_similarity=0.5,
    )

    assert isinstance(result, ChatResponse)
    assert result.answer == (
        "RAG retrieves relevant knowledge [Source 1]."
    )
    assert result.retrieved_chunks == 2
    assert len(result.sources) == 2


def test_retrieval_receives_correct_parameters(
    pipeline,
    retrieved_chunks,
):
    pipeline.retrieval_service.retrieve.return_value = (
        retrieved_chunks
    )

    pipeline.answer_generator.generate_answer.return_value = (
        "Test answer."
    )

    pipeline.ask(
        question="How does RAG work?",
        top_k=3,
        document_id="doc1",
        min_similarity=0.6,
    )

    pipeline.retrieval_service.retrieve.assert_called_once_with(
        query="How does RAG work?",
        top_k=3,
        document_id="doc1",
        min_similarity=0.6,
    )


def test_question_whitespace_is_stripped(
    pipeline,
    retrieved_chunks,
):
    pipeline.retrieval_service.retrieve.return_value = (
        retrieved_chunks
    )

    pipeline.answer_generator.generate_answer.return_value = (
        "Test answer."
    )

    result = pipeline.ask("  What is RAG?  ")

    assert result.question == "What is RAG?"


def test_empty_question_raises_error(pipeline):
    with pytest.raises(ValueError, match="Question cannot be empty"):
        pipeline.ask("   ")

    pipeline.retrieval_service.retrieve.assert_not_called()


def test_no_retrieved_chunks_returns_abstention(pipeline):
    pipeline.retrieval_service.retrieve.return_value = []

    pipeline.answer_generator.generate_answer.return_value = (
        AnswerGenerator.ABSTENTION_MESSAGE
    )

    result = pipeline.ask("What is the capital of Mars?")

    assert result.answer == AnswerGenerator.ABSTENTION_MESSAGE
    assert result.sources == []
    assert result.retrieved_chunks == 0

    pipeline.answer_generator.generate_answer.assert_called_once_with(
        question="What is the capital of Mars?",
        retrieved_chunks=[],
    )


def test_source_citations_preserve_chunk_order(
    pipeline,
    retrieved_chunks,
):
    pipeline.retrieval_service.retrieve.return_value = (
        retrieved_chunks
    )

    pipeline.answer_generator.generate_answer.return_value = (
        "Test answer."
    )

    result = pipeline.ask("Explain RAG.")

    assert result.sources[0].source_label == "[Source 1]"
    assert result.sources[0].filename == "rag_guide.pdf"
    assert result.sources[0].page == 1
    assert result.sources[0].chunk_id == "doc1_0"

    assert result.sources[1].source_label == "[Source 2]"
    assert result.sources[1].filename == "embedding_guide.pdf"
    assert result.sources[1].page == 3


def test_source_similarity_and_distance_are_preserved(
    pipeline,
    retrieved_chunks,
):
    pipeline.retrieval_service.retrieve.return_value = (
        retrieved_chunks
    )

    pipeline.answer_generator.generate_answer.return_value = (
        "Test answer."
    )

    result = pipeline.ask("Explain embeddings.")

    assert result.sources[0].similarity == 0.75
    assert result.sources[0].distance == 0.25

    assert result.sources[1].similarity == 0.65
    assert result.sources[1].distance == 0.35


def test_page_can_be_missing(
    pipeline,
):
    chunks = [
        {
            "id": "doc3_0",
            "content": "A text document passage.",
            "metadata": {
                "document_id": "doc3",
                "source": "notes.txt",
            },
            "distance": 0.2,
            "similarity": 0.8,
        }
    ]

    pipeline.retrieval_service.retrieve.return_value = chunks

    pipeline.answer_generator.generate_answer.return_value = (
        "Test answer."
    )

    result = pipeline.ask("What is in the notes?")

    assert result.sources[0].filename == "notes.txt"
    assert result.sources[0].page is None


def test_generator_receives_same_chunks_as_retrieval(
    pipeline,
    retrieved_chunks,
):
    pipeline.retrieval_service.retrieve.return_value = (
        retrieved_chunks
    )

    pipeline.answer_generator.generate_answer.return_value = (
        "Test answer."
    )

    pipeline.ask("Explain RAG.")

    pipeline.answer_generator.generate_answer.assert_called_once_with(
        question="Explain RAG.",
        retrieved_chunks=retrieved_chunks,
    )

