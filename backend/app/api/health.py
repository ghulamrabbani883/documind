
from fastapi import APIRouter

from app.core.config import settings
from app.services.vector_store import VectorStoreService

router = APIRouter()


@router.get("/health", tags=["Health"])
async def health_check() -> dict[str, str]:
    return {
        "status": "healthy",
        "application": settings.APP_NAME,
        "version": settings.APP_VERSION,
    }


@router.get("/ready", tags=["Health"])
async def readiness_check() -> dict[str, object]:
    """Report whether persistent storage is reachable."""

    try:
        vector_store = VectorStoreService()
        return {
            "status": "ready",
            "persistent_storage": True,
            "indexed_chunks": vector_store.count(),
            "gemini_configured": bool(settings.GEMINI_API_KEY.strip()),
        }
    except Exception as exc:
        return {
            "status": "not_ready",
            "persistent_storage": False,
            "indexed_chunks": 0,
            "gemini_configured": bool(settings.GEMINI_API_KEY.strip()),
            "error": str(exc),
        }
