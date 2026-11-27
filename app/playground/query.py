import asyncio
import json
import logging

# from sentence_transformers import SentenceTransformer
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.constants.chunk_strategies import ChunkStrategy
from app.constants.sim_methods import SimMethod
from app.core.database import session_manager
from app.core.logging import configure_logging
from app.playground.write_report import evaluate_query_answer, write_eval_report
from app.rag.domain.models import EmbeddingModel
from app.rag.embedding_client.openai import embed_texts_async
from app.rag.evaluation.set import evaluation_set

configure_logging(logging.INFO)

logger = logging.getLogger("Query")

questions = [
    {
        "q": question_item.get("question"),
        "must_contain": question_item["must_contain"],
        "answerable": question_item["answerable"],
    }
    for question_item in evaluation_set
]


async def get_top_k_answers(
    session: AsyncSession,
    top_k: int,
    query_embeddings: list[float],
    strategy: ChunkStrategy = ChunkStrategy.HYBRID,
    similarity_method: SimMethod = SimMethod.COSINE,
    threshold: float = 0.6,
):
    result_cursor = await session.execute(
        text(f"""
                SELECT
                    id,
                    content,
                    1 - (embedding {similarity_method.value} :user_query_emb) AS similarity_score
                FROM chunks
                WHERE chunk_strategy = :strategy AND 1 - (embedding {similarity_method.value} :user_query_emb) >= :threshold
                ORDER BY embedding {similarity_method.value} :user_query_emb
                LIMIT :top_k;
            """),
        {"user_query_emb": json.dumps(query_embeddings), "strategy": strategy, "top_k": top_k, "threshold": threshold},
    )
    result = result_cursor.all()
    return result


async def run_input_check(strategy=ChunkStrategy.HYBRID):
    queries = [item.get("q", "") for item in questions]

    # embedding_vector = model.encode(inputs=queries)
    embedding_vector = await embed_texts_async(queries, EmbeddingModel.TEXT_EMBEDDING_GEMMA_300M_QAT, batch_size=32)

    sim_method = SimMethod.COSINE
    evaluation_results: list[dict[str, str | int | float | None]] = []
    ranks = []
    async with session_manager.session() as session:
        for question, embeddings in zip(questions, embedding_vector):
            result = await get_top_k_answers(
                session, top_k=5, query_embeddings=embeddings, strategy=strategy, similarity_method=sim_method
            )
            logger.info(f"[Distance Method]: {sim_method}")
            logger.info("[Query]: %s", question.get("q"))
            for item_result in result:
                logger.info(f"[Item]: {item_result}")

            evaluation_res = evaluate_query_answer(
                question["must_contain"], [(item[1], item[2]) for item in result], question["answerable"]
            )
            ranks.append(evaluation_res.get("rank"))
            evaluation_results.append(
                {
                    "query": question.get("q", "").strip(),
                    "answerable": question.get("answerable", True),
                    **evaluation_res,
                }
            )
            for k, v in evaluation_res.items():
                logger.info(f"[Evaluation]: {k}, {v}")

    write_eval_report(evaluation_results, ranks, strategy, sim_method, EmbeddingModel.TEXT_EMBEDDING_GEMMA_300M_QAT)


if __name__ == "__main__":
    strategy = ChunkStrategy.HYBRID
    asyncio.run(run_input_check(strategy))
