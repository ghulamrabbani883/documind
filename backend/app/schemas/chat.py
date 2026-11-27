
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Question to ask about uploaded documents.",
    )

    document_id: str | None = Field(
        default=None,
        description="Optional document ID to restrict retrieval.",
    )

    top_k: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Maximum number of relevant chunks to retrieve.",
    )

    min_similarity: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Minimum cosine similarity for retrieved chunks.",
    )


class ChatSource(BaseModel):
    source_label: str
    document_id: str
    filename: str
    page: int | None = None
    chunk_id: str
    content: str
    similarity: float
    distance: float


class ChatResponse(BaseModel):
    question: str
    answer: str
    sources: list[ChatSource]
    retrieved_chunks: int
