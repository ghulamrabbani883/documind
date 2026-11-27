
from typing import Literal

from pydantic import BaseModel


class DocumentUploadResult(BaseModel):
    filename: str
    document_id: str | None = None
    status: Literal["success", "error"]

    pages_extracted: int | None = None
    character_count: int = 0
    preview: str | None = None

    error: str | None = None


class DocumentUploadResponse(BaseModel):
    total_files: int
    successful_files: int
    failed_files: int

    results: list[DocumentUploadResult]


class DocumentMetadata(BaseModel):
    document_id: str
    filename: str
    file_type: str
    chunk_count: int
    pages_extracted: int | None = None
    character_count: int = 0
    uploaded_at: str | None = None


class DocumentListResponse(BaseModel):
    total_documents: int
    documents: list[DocumentMetadata]


class DocumentDeleteResponse(BaseModel):
    document_id: str
    deleted_chunks: int
