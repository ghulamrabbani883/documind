
import logging
from collections.abc import Callable, Iterable, Sequence
from functools import lru_cache

logger = logging.getLogger(__name__)

EmbeddingFunction = Callable[[list[str]], Sequence[Iterable[float]]]


def _create_embedding_function() -> EmbeddingFunction:
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

    return ONNXMiniLM_L6_V2(
        preferred_providers=["CPUExecutionProvider"],
    )


class EmbeddingService:
    def __init__(self) -> None:
        self.embedding_function = _create_embedding_function()
        logger.info("Configured local all-MiniLM-L6-v2 ONNX embeddings on CPU.")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError("Cannot generate embeddings for empty text.")

        return [
            [float(value) for value in embedding]
            for embedding in self.embedding_function(texts)
        ]

    def embed_query(self, query: str) -> list[float]:
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        return self.embed_documents([query.strip()])[0]


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService()
