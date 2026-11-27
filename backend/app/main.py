
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.chat import router as chat_router
from app.api.documents import router as documents_router
from app.api.health import router as health_router
from app.core.config import settings

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "AI-powered document question-answering system "
        "using Retrieval-Augmented Generation."
    ),
    debug=settings.DEBUG,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.FRONTEND_URL],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Health endpoints
app.include_router(
    health_router,
    prefix=settings.API_V1_PREFIX,
)

# Document ingestion endpoints
app.include_router(
    documents_router,
    prefix=settings.API_V1_PREFIX,
)

# Chat endpoints
app.include_router(
    chat_router,
    prefix=settings.API_V1_PREFIX,
)


@app.get("/", tags=["Root"])
async def root() -> dict[str, str]:
    return {
        "message": "Welcome to DocuMind API",
        "docs": "/docs",
        "health": f"{settings.API_V1_PREFIX}/health",
    }
