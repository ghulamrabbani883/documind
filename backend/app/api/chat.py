
import logging

from fastapi import APIRouter, HTTPException
from starlette.concurrency import run_in_threadpool

from app.schemas.chat import ChatRequest, ChatResponse
from app.services.rag_pipeline import (
    RAGPipeline,
    get_rag_pipeline,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post("", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
) -> ChatResponse:
    """
    Answer a question using uploaded documents.

    Retrieves relevant document chunks and generates a
    grounded answer with source citations.
    """
    try:
        pipeline = get_rag_pipeline()

        response = await run_in_threadpool(
            pipeline.ask,
            question=request.question,
            top_k=request.top_k,
            document_id=request.document_id,
            min_similarity=request.min_similarity,
        )

        return response

    except ValueError as exc:
        logger.warning("Invalid chat request: %s", exc)
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("Chat request failed.")

        raise HTTPException(
            status_code=500,
            detail="An error occurred while generating your answer.",
        ) from exc
