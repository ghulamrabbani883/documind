
import pytest

from langchain_core.documents import Document

from app.services.chunking import DocumentChunker, chunk_documents


def create_document(text: str) -> Document:
    return Document(
        page_content=text,
        metadata={
            "source": "sample.pdf",
            "document_id": "doc-123",
            "file_type": "pdf",
            "page": 2,
        },
    )


def test_chunking_creates_multiple_chunks():
    text = "Machine learning is powerful. " * 100

    chunks = chunk_documents(
        [create_document(text)],
        chunk_size=200,
        chunk_overlap=40,
    )

    assert len(chunks) > 1

    assert all(
        len(chunk.page_content) <= 200
        for chunk in chunks
    )


def test_chunk_metadata_is_preserved():
    chunks = chunk_documents(
        [create_document("Artificial intelligence. " * 30)],
        chunk_size=100,
        chunk_overlap=20,
    )

    assert len(chunks) > 0

    for chunk in chunks:
        assert chunk.metadata["source"] == "sample.pdf"
        assert chunk.metadata["document_id"] == "doc-123"
        assert chunk.metadata["file_type"] == "pdf"
        assert chunk.metadata["page"] == 2
        assert "chunk_index" in chunk.metadata


def test_chunk_indices_are_sequential():
    chunks = chunk_documents(
        [create_document("Testing chunk indices. " * 50)],
        chunk_size=100,
        chunk_overlap=20,
    )

    indices = [
        chunk.metadata["chunk_index"]
        for chunk in chunks
    ]

    assert indices == list(range(len(chunks)))


def test_empty_document_list_returns_empty_list():
    assert chunk_documents([]) == []


def test_invalid_chunk_size_raises_error():
    with pytest.raises(ValueError):
        DocumentChunker(chunk_size=0)


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        DocumentChunker(
            chunk_size=100,
            chunk_overlap=100,
        )


def test_negative_overlap_raises_error():
    with pytest.raises(ValueError):
        DocumentChunker(
            chunk_size=100,
            chunk_overlap=-1,
        )


def test_chunking_multiple_documents():
    documents = [
        create_document("First document. " * 30),
        Document(
            page_content="Second document. " * 30,
            metadata={
                "source": "second.txt",
                "document_id": "doc-456",
                "file_type": "txt",
            },
        ),
    ]

    chunks = chunk_documents(
        documents,
        chunk_size=100,
        chunk_overlap=20,
    )

    document_ids = {
        chunk.metadata["document_id"]
        for chunk in chunks
    }

    assert document_ids == {"doc-123", "doc-456"}
