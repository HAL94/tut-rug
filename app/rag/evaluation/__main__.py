import asyncio

from app.constants.embedding_model import TEXT_EMBEDDING_GEMMA_300M_QAT as MODEL_NAME
from app.rag.embedding_client.openai import embed_texts_async
from app.rag.evaluation.runner import eval_documents


async def start_evaluation():
    async def embedding_method(questions: list[str]) -> list[list[float]]:
        return await embed_texts_async(questions, MODEL_NAME, batch_size=32)

    await eval_documents(embedding_method)


if __name__ == "__main__":
    asyncio.run(start_evaluation())
