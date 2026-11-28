from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document

import app.api.documents as documents_module


def create_document(document_id: str, chunk_index: int = 0) -> Document:
    return Document(
        page_content=f"Chunk {chunk_index}",
        metadata={
            "document_id": document_id,
            "chunk_index": chunk_index,
        },
    )


def test_index_document_processes_bounded_batches(monkeypatch):
    source_document = create_document("doc-123")
    chunks = [
        create_document("doc-123", chunk_index=index)
        for index in range(documents_module.EMBEDDING_BATCH_SIZE + 1)
    ]
    embedding_service = MagicMock()
    embedding_service.embed_documents.side_effect = (
        lambda texts: [[0.1, 0.2, 0.3] for _ in texts]
    )
    vector_store = MagicMock()
    vector_store.add_documents.side_effect = (
        lambda documents, embeddings: [
            f"chunk-{index}" for index in range(len(documents))
        ]
    )

    monkeypatch.setattr(
        documents_module,
        "chunk_documents",
        lambda documents: chunks,
    )
    monkeypatch.setattr(
        documents_module,
        "get_embedding_service",
        lambda: embedding_service,
    )
    monkeypatch.setattr(
        documents_module,
        "VectorStoreService",
        lambda: vector_store,
    )

    indexed_count = documents_module._index_document([source_document])

    assert indexed_count == len(chunks)
    assert [
        len(call.args[0])
        for call in embedding_service.embed_documents.call_args_list
    ] == [documents_module.EMBEDDING_BATCH_SIZE, 1]
    assert [
        len(call.kwargs["documents"])
        for call in vector_store.add_documents.call_args_list
    ] == [documents_module.EMBEDDING_BATCH_SIZE, 1]


def test_index_document_rolls_back_after_batch_failure(monkeypatch):
    source_document = create_document("doc-123")
    chunks = [
        create_document("doc-123", chunk_index=index)
        for index in range(documents_module.EMBEDDING_BATCH_SIZE + 1)
    ]
    embedding_service = MagicMock()
    embedding_service.embed_documents.side_effect = [
        [[0.1, 0.2, 0.3] for _ in range(documents_module.EMBEDDING_BATCH_SIZE)],
        RuntimeError("Embedding failed."),
    ]
    vector_store = MagicMock()
    vector_store.add_documents.return_value = ["chunk-0"]

    monkeypatch.setattr(
        documents_module,
        "chunk_documents",
        lambda documents: chunks,
    )
    monkeypatch.setattr(
        documents_module,
        "get_embedding_service",
        lambda: embedding_service,
    )
    monkeypatch.setattr(
        documents_module,
        "VectorStoreService",
        lambda: vector_store,
    )

    with pytest.raises(RuntimeError, match="Embedding failed"):
        documents_module._index_document([source_document])

    vector_store.add_documents.assert_called_once()
    vector_store.delete_document.assert_called_once_with("doc-123")
