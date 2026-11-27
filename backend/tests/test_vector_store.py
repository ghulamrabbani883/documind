
import pytest
from langchain_core.documents import Document

from app.services.vector_store import VectorStoreService


@pytest.fixture
def vector_store(tmp_path):
    return VectorStoreService(
        persist_directory=str(tmp_path / "chroma_test"),
        collection_name="test_documents",
    )


def create_document(
    document_id: str = "doc-123",
    chunk_index: int = 0,
    content: str = "Retrieval augmented generation combines retrieval and generation.",
) -> Document:
    return Document(
        page_content=content,
        metadata={
            "source": "sample.pdf",
            "document_id": document_id,
            "file_type": "pdf",
            "page": 1,
            "chunk_index": chunk_index,
        },
    )


def test_initial_collection_is_empty(vector_store):
    assert vector_store.count() == 0


def test_add_documents(vector_store):
    documents = [
        create_document(chunk_index=0),
        create_document(
            chunk_index=1,
            content="Semantic search retrieves relevant information.",
        ),
    ]

    embeddings = [
        [0.1, 0.2, 0.3],
        [0.2, 0.3, 0.4],
    ]

    ids = vector_store.add_documents(documents, embeddings)

    assert len(ids) == 2
    assert vector_store.count() == 2


def test_similarity_search(vector_store):
    documents = [
        create_document(chunk_index=0),
        create_document(
            chunk_index=1,
            content="Vector databases store numerical representations.",
        ),
    ]

    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]

    vector_store.add_documents(documents, embeddings)

    results = vector_store.similarity_search(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=1,
    )

    assert len(results) == 1
    assert results[0]["metadata"]["document_id"] == "doc-123"
    assert results[0]["distance"] == pytest.approx(0.0)


def test_search_with_document_filter(vector_store):
    documents = [
        create_document(document_id="doc-123", chunk_index=0),
        create_document(document_id="doc-456", chunk_index=0),
    ]

    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]

    vector_store.add_documents(documents, embeddings)

    results = vector_store.similarity_search(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=5,
        where={"document_id": "doc-456"},
    )

    assert len(results) == 1
    assert results[0]["metadata"]["document_id"] == "doc-456"


def test_delete_document(vector_store):
    documents = [
        create_document(document_id="doc-123", chunk_index=0),
        create_document(document_id="doc-123", chunk_index=1),
        create_document(document_id="doc-456", chunk_index=0),
    ]

    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]

    vector_store.add_documents(documents, embeddings)

    deleted_count = vector_store.delete_document("doc-123")

    assert deleted_count == 2
    assert vector_store.count() == 1


def test_reset_collection(vector_store):
    vector_store.add_documents(
        [create_document()],
        [[1.0, 0.0, 0.0]],
    )

    assert vector_store.count() == 1

    vector_store.reset_collection()

    assert vector_store.count() == 0


def test_upsert_does_not_create_duplicate_chunks(vector_store):
    document = create_document()

    vector_store.add_documents(
        [document],
        [[1.0, 0.0, 0.0]],
    )

    vector_store.add_documents(
        [document],
        [[0.0, 1.0, 0.0]],
    )

    assert vector_store.count() == 1


def test_document_and_embedding_count_must_match(vector_store):
    with pytest.raises(ValueError):
        vector_store.add_documents(
            [create_document()],
            [],
        )


def test_empty_query_embedding_raises_error(vector_store):
    with pytest.raises(ValueError):
        vector_store.similarity_search([])


def test_invalid_top_k_raises_error(vector_store):
    with pytest.raises(ValueError):
        vector_store.similarity_search(
            [1.0, 0.0, 0.0],
            top_k=0,
        )


def test_empty_search_returns_empty_list(vector_store):
    results = vector_store.similarity_search(
        [1.0, 0.0, 0.0]
    )

    assert results == []


def test_delete_nonexistent_document(vector_store):
    deleted_count = vector_store.delete_document("missing-doc")

    assert deleted_count == 0
    assert vector_store.count() == 0


def test_duplicate_chunk_ids_are_rejected(vector_store):
    documents = [
        create_document(chunk_index=0),
        create_document(chunk_index=0),
    ]

    with pytest.raises(ValueError):
        vector_store.add_documents(
            documents,
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
        )


def test_invalid_metadata_is_rejected(vector_store):
    document = create_document()
    document.metadata["invalid_field"] = ["not", "supported"]

    with pytest.raises(ValueError):
        vector_store.add_documents(
            [document],
            [[1.0, 0.0, 0.0]],
        )



def test_data_persists_after_reopening_client(tmp_path):
    persist_directory = str(tmp_path / "persistent_chroma")

    # First client: store a document.
    first_store = VectorStoreService(
        persist_directory=persist_directory,
        collection_name="persistence_test",
    )

    first_store.add_documents(
        [create_document()],
        [[1.0, 0.0, 0.0]],
    )

    assert first_store.count() == 1

    # Release the first client.
    del first_store

    # Second client: reopen the same persistent database.
    second_store = VectorStoreService(
        persist_directory=persist_directory,
        collection_name="persistence_test",
    )

    assert second_store.count() == 1

    results = second_store.similarity_search(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=1,
    )

    assert len(results) == 1
    assert results[0]["metadata"]["document_id"] == "doc-123"
