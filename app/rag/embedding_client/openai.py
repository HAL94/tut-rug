import asyncio
import logging
import os

from openai import AsyncOpenAI

from app.core.config import settings
from app.core.logging import configure_logging
from app.rag.domain.models import EmbeddingModel

configure_logging()

logger = logging.getLogger("EmbeddingClient")
logger.setLevel(logging.INFO)

LM_STUDIO_BASE_URL = os.getenv("LM_STUDIO_BASE_URL", settings.EMBEDDING_API_BASE)

# Async client (handy for your async ingestion pipeline)
async_client = AsyncOpenAI(
    base_url=LM_STUDIO_BASE_URL,
    api_key=os.getenv("LM_STUDIO_API_KEY", "lm-studio"),
)


async def embed_texts_async(texts: list[str], model: str, batch_size: int = 32) -> list[list[float]]:
    """Async version for use inside async ingestion functions."""
    all_embeddings: list[list[float]] = []

    logger.info(LM_STUDIO_BASE_URL)

    for i in range(0, len(texts), batch_size):
        batch = [t.replace("\n", " ") for t in texts[i : i + batch_size]]
        response = await async_client.embeddings.create(
            model=model,
            input=batch,
        )
        sorted_data = sorted(response.data, key=lambda item: item.index)
        all_embeddings.extend([item.embedding for item in sorted_data])

    return all_embeddings


async def _run_model():
    embeddings = await embed_texts_async(
        [
            "Which team should an employee contact if they feel unsafe traveling to a particular location on behalf of GitLab?"
        ],
        EmbeddingModel.TEXT_EMBEDDING_GEMMA_300M_QAT.value,
    )
    print(embeddings[0])


if __name__ == "__main__":
    asyncio.run(_run_model())
