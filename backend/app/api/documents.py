
import asyncio
import logging
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile
from langchain_core.documents import Document

from app.core.config import settings
from app.schemas.document import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentMetadata,
    DocumentUploadResponse,
    DocumentUploadResult,
)
from app.services.chunking import chunk_documents
from app.services.document_loader import load_document
from app.services.embedding import get_embedding_service
from app.services.vector_store import VectorStoreService
from app.utils.file_validation import (
    validate_filename,
    validate_file_size,
)

logger = logging.getLogger(__name__)

router = APIRouter()
EMBEDDING_BATCH_SIZE = 32


def _index_document(documents: list[Document]) -> int:
    """
    Chunk, embed, and persist extracted document content.

    Rolls back any partially stored chunks if indexing fails.
    """
    if not documents:
        raise ValueError("No text could be extracted from this document.")

    document_id = str(documents[0].metadata.get("document_id", ""))

    if not document_id:
        raise ValueError("Document metadata is missing document_id.")

    vector_store = VectorStoreService()

    try:
        # Step 1: Split extracted documents into overlapping chunks.
        chunks = chunk_documents(documents)

        if not chunks:
            raise ValueError(
                "No searchable text could be extracted from this document."
            )

        # Step 2: Embed and persist bounded batches to limit peak memory.
        embedding_service = get_embedding_service()
        indexed_chunks = 0

        for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
            batch = chunks[start : start + EMBEDDING_BATCH_SIZE]
            embeddings = embedding_service.embed_documents(
                [chunk.page_content for chunk in batch]
            )
            stored_ids = vector_store.add_documents(
                documents=batch,
                embeddings=embeddings,
            )
            indexed_chunks += len(stored_ids)

        logger.info(
            "Indexed document %s: %d chunks stored",
            document_id,
            indexed_chunks,
        )

        return indexed_chunks

    except Exception:
        # Remove any chunks that may have been inserted before failure.
        try:
            vector_store.delete_document(document_id)
        except Exception:
            logger.exception(
                "Failed to roll back ChromaDB entries for %s",
                document_id,
            )

        raise


@router.post(
    "/documents/upload",
    response_model=DocumentUploadResponse,
    tags=["Documents"],
)
async def upload_documents(
    files: list[UploadFile] = File(...),
) -> DocumentUploadResponse:
    """
    Upload multiple PDF, DOCX, and TXT documents.

    Extracts text, chunks it, generates embeddings, persists
    vectors in ChromaDB, and stores the original files.

    A document is reported as successful only after indexing
    and file storage have both completed.
    """
    results: list[DocumentUploadResult] = []
    indexed_document_ids: set[str] = set()

    upload_directory = Path(settings.UPLOAD_DIRECTORY).resolve()
    upload_directory.mkdir(parents=True, exist_ok=True)

    for upload in files:
        filename = upload.filename or ""
        stored_path: Path | None = None
        document_id: str | None = None

        try:
            safe_filename = validate_filename(filename)

            max_size_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024

            # Read at most one byte beyond the configured limit.
            content = await upload.read(max_size_bytes + 1)

            validate_file_size(
                content,
                settings.MAX_UPLOAD_SIZE_MB,
            )

            document_id = str(uuid4())

            # Extract text and preserve source/page metadata.
            documents = load_document(
                content=content,
                filename=safe_filename,
                document_id=document_id,
            )

            extracted_text = "\n\n".join(
                document.page_content for document in documents
            )

            if not extracted_text.strip():
                raise ValueError(
                    "No readable text could be extracted from this document."
                )

            extension = Path(safe_filename).suffix.lower()
            pages_extracted = len(documents) if extension == ".pdf" else None

            for document in documents:
                document.metadata["character_count"] = len(extracted_text)
                document.metadata["pages_extracted"] = pages_extracted
                document.metadata["uploaded_at"] = datetime.now(
                    timezone.utc
                ).isoformat()

            # Indexing runs in a worker thread to avoid blocking FastAPI.
            indexed_chunks = await asyncio.to_thread(
                _index_document,
                documents,
            )
            indexed_document_ids.add(document_id)

            # Store the original file after successful indexing.
            stored_path = upload_directory / f"{document_id}{extension}"

            await asyncio.to_thread(stored_path.write_bytes, content)

            results.append(
                DocumentUploadResult(
                    filename=safe_filename,
                    document_id=document_id,
                    status="success",
                    pages_extracted=pages_extracted,
                    character_count=len(extracted_text),
                    preview=extracted_text[:300],
                )
            )

            logger.info(
                "Successfully uploaded and indexed %s "
                "(document_id=%s, chunks=%d)",
                safe_filename,
                document_id,
                indexed_chunks,
            )

        except ValueError as exc:
            # Remove the original file if it was already written.
            if stored_path is not None:
                stored_path.unlink(missing_ok=True)
            if document_id in indexed_document_ids:
                try:
                    VectorStoreService().delete_document(document_id)
                except Exception:
                    logger.exception(
                        "Failed to roll back vectors for %s",
                        document_id,
                    )
                indexed_document_ids.discard(document_id)

            logger.warning(
                "Document processing failed for %s: %s",
                filename or "unknown",
                exc,
            )

            results.append(
                DocumentUploadResult(
                    filename=filename or "unknown",
                    status="error",
                    error=str(exc),
                )
            )

        except Exception:
            if stored_path is not None:
                stored_path.unlink(missing_ok=True)
            if document_id in indexed_document_ids:
                try:
                    VectorStoreService().delete_document(document_id)
                except Exception:
                    logger.exception(
                        "Failed to roll back vectors for %s",
                        document_id,
                    )
                indexed_document_ids.discard(document_id)

            logger.exception(
                "Unexpected error while uploading/indexing %s",
                filename or "unknown",
            )

            results.append(
                DocumentUploadResult(
                    filename=filename or "unknown",
                    status="error",
                    error=(
                        "An unexpected error occurred while "
                        "uploading and indexing the document."
                    ),
                )
            )

        finally:
            await upload.close()

    successful_files = sum(
        result.status == "success" for result in results
    )

    failed_files = len(results) - successful_files

    return DocumentUploadResponse(
        total_files=len(results),
        successful_files=successful_files,
        failed_files=failed_files,
        results=results,
    )


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    tags=["Documents"],
)
async def list_documents() -> DocumentListResponse:
    """List uploaded documents and their indexed chunk metadata."""

    vector_store = VectorStoreService()
    records = vector_store.list_documents()

    documents = [
        DocumentMetadata(
            document_id=str(record["document_id"]),
            filename=str(record["filename"]),
            file_type=str(record["file_type"]),
            chunk_count=int(record["chunk_count"]),
            pages_extracted=record["pages_extracted"],
            character_count=int(record["character_count"] or 0),
            uploaded_at=record["uploaded_at"],
        )
        for record in records
    ]

    return DocumentListResponse(
        total_documents=len(documents),
        documents=documents,
    )


@router.delete(
    "/documents/{document_id}",
    response_model=DocumentDeleteResponse,
    tags=["Documents"],
)
async def delete_document(
    document_id: str,
) -> DocumentDeleteResponse:
    """Delete a document, its chunks, and its uploaded original."""

    vector_store = VectorStoreService()
    deleted_chunks = vector_store.delete_document(document_id)

    upload_directory = Path(settings.UPLOAD_DIRECTORY).resolve()
    removed_file = False

    if upload_directory.exists():
        for stored_file in upload_directory.iterdir():
            if stored_file.is_file() and stored_file.stem == document_id:
                stored_file.unlink(missing_ok=True)
                removed_file = True

    if deleted_chunks == 0 and not removed_file:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    logger.info(
        "Deleted document %s: %d chunks",
        document_id,
        deleted_chunks,
    )

    return DocumentDeleteResponse(
        document_id=document_id,
        deleted_chunks=deleted_chunks,
    )


@router.delete(
    "/documents",
    response_model=dict[str, int],
    tags=["Documents"],
)
async def reset_documents() -> dict[str, int]:
    """Clear all indexed chunks and uploaded original files."""

    vector_store = VectorStoreService()
    deleted_chunks = vector_store.count()
    vector_store.reset_collection()

    upload_directory = Path(settings.UPLOAD_DIRECTORY).resolve()
    deleted_files = 0

    if upload_directory.exists():
        for stored_file in upload_directory.iterdir():
            if stored_file.is_file():
                stored_file.unlink()
                deleted_files += 1

    logger.warning(
        "Reset knowledge base: %d chunks and %d files deleted",
        deleted_chunks,
        deleted_files,
    )

    return {
        "deleted_chunks": deleted_chunks,
        "deleted_files": deleted_files,
    }
