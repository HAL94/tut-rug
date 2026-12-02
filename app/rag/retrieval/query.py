import asyncio
import logging

from sqlalchemy import func, literal, select, union
from sqlalchemy.ext.asyncio import AsyncSession

from app.constants.chunk_strategies import ChunkStrategy
from app.constants.sim_methods import SimMethod
from app.core.database import session_manager
from app.core.logging import configure_logging
from app.models import Chunk
from app.rag.domain.models import EmbeddingModel
from app.rag.embedding_client.openai import embed_texts_async
from app.rag.evaluation.set import evaluation_set
from app.rag.retrieval.keyword import keyword_answers_bm25_cte
from app.rag.retrieval.semantic import semantic_answers_cte
from app.rag.retrieval.write_report import evaluate_query_answer, write_eval_report

configure_logging(logging.INFO)

logger = logging.getLogger("Query")

MODEL = EmbeddingModel.TEXT_EMBEDDING_GEMMA_300M_QAT
STRATEGY = ChunkStrategy.HYBRID
THRESHOLD = 0.8


questions = [
    {
        "q": question_item.get("question"),
        "must_contain": question_item["must_contain"],
        "answerable": question_item["answerable"],
    }
    for question_item in evaluation_set
]


async def get_top_k_answers_hybrid(
    session: AsyncSession,
    top_k: int,
    query: str,
    query_embeddings: list[float],
    strategy: ChunkStrategy = ChunkStrategy.HYBRID,
    threshold: float = THRESHOLD,
    rrf_k: int = 60,
):
    semantic_candidates = semantic_answers_cte(query_embeddings, strategy=strategy, threshold=threshold)
    keyword_candidates = keyword_answers_bm25_cte(query=query)
    candidate_ids = union(
        select(semantic_candidates.c.chunk_id),
        select(keyword_candidates.c.chunk_id),
    ).cte("candidate_ids")

    semantic_contribution = func.coalesce(
        1.0 / (rrf_k + semantic_candidates.c.rank),
        0.0,
    )

    keyword_contribution = func.coalesce(
        1.0 / (rrf_k + keyword_candidates.c.rank),
        0.0,
    )

    rrf_score = semantic_contribution + keyword_contribution

    stmt = (
        select(
            Chunk.id,
            Chunk.content,
            rrf_score.label("rrf_score"),
            semantic_candidates.c.similarity,
            keyword_candidates.c.score.label("keyword_score"),
        )
        .join(
            candidate_ids,
            Chunk.id == candidate_ids.c.chunk_id,
        )
        .outerjoin(
            semantic_candidates,
            Chunk.id == semantic_candidates.c.chunk_id,
        )
        .outerjoin(
            keyword_candidates,
            Chunk.id == keyword_candidates.c.chunk_id,
        )
        .order_by(
            rrf_score.desc(),
            semantic_candidates.c.rank.asc().nulls_last(),
            keyword_candidates.c.rank.asc().nulls_last(),
            Chunk.id.asc(),
        )
        .limit(top_k)
    )

    results = (await session.execute(stmt)).all()
    return [(item[1], item[2]) for item in results]


async def get_top_k_semantic_weighted_rrf(
    session: AsyncSession,
    query: str,
    query_embeddings: list[float],
    candidates: int = 100,
    strategy: ChunkStrategy = ChunkStrategy.HYBRID,
    threshold: float = THRESHOLD,
    rrf_k: int = 60,
    keyword_weight: float = 0.3,
    final_limit: int = 5,
):
    semantic_candidates_cte = semantic_answers_cte(
        query_embeddings=query_embeddings, threshold=threshold, strategy=strategy, candidate_limit=candidates
    )
    keyword_candidates = keyword_answers_bm25_cte(query=query, candidate_limit=candidates)
    # 4. Weighted reciprocal-rank contributions
    semantic_contribution = literal(1.0) / (rrf_k + semantic_candidates_cte.c.rank)
    keyword_contribution = literal(keyword_weight) / (rrf_k + keyword_candidates.c.rank)
    weighted_rrf_score = (
        semantic_contribution
        + func.coalesce(
            keyword_contribution,
            literal(0.0),
        )
    ).label("weighted_rrf_score")
    stmt = (
        select(
            Chunk,
            semantic_candidates_cte.c.rank.label("semantic_rank"),
            semantic_candidates_cte.c.similarity.label("similarity"),
            keyword_candidates.c.score.label("keyword_score"),
            keyword_candidates.c.rank.label("keyword_rank"),
            weighted_rrf_score,
        )
        .join(
            semantic_candidates_cte,
            Chunk.id == semantic_candidates_cte.c.chunk_id,
        )
        .outerjoin(
            keyword_candidates,
            Chunk.id == keyword_candidates.c.chunk_id,
        )
        .order_by(
            weighted_rrf_score.desc(),
            semantic_candidates_cte.c.rank.asc(),
            Chunk.id.asc(),
        )
        .limit(final_limit)
    )

    results = (await session.execute(stmt)).all()
    return [(item[0].content, item[5]) for item in results]


async def get_top_k_answers(
    session: AsyncSession,
    top_k: int,
    query_embeddings: list[float],
    strategy: ChunkStrategy = STRATEGY,
    threshold: float = THRESHOLD,
):
    similarity_score = literal(1.0) - Chunk.embedding.cosine_distance(query_embeddings)

    stmt = (
        select(
            Chunk.id,
            Chunk.content,
            similarity_score.label("similarity_score"),
        )
        .where(Chunk.chunk_strategy == strategy.value, similarity_score >= threshold)
        .order_by(Chunk.embedding.cosine_distance(query_embeddings))
        .limit(top_k)
    )

    result_cursor = await session.execute(
        stmt,
    )
    result = result_cursor.all()
    return [(item[1], item[2]) for item in result]


async def run_input_check(strategy=STRATEGY):
    queries = [item.get("q", "") for item in questions]

    # embedding_vector = model.encode(inputs=queries)
    embedding_vector = await embed_texts_async(queries, MODEL, batch_size=32)
    evaluation_results: list[dict[str, str | int | float | None]] = []
    ranks = []
    async with session_manager.session() as session:
        for question, embeddings in zip(questions, embedding_vector):
            result = await get_top_k_answers_hybrid(
                session=session, query=question.get("q"), top_k=5, query_embeddings=embeddings
            )
            # result = await get_top_k_semantic_weighted_rrf(
            #     session, final_limit=5, query=question.get("q"), query_embeddings=embeddings, strategy=strategy
            # )
            # result = await get_top_k_answers(
            #     query_embeddings=embeddings,
            #     top_k=5,
            #     session=session,
            #     threshold=THRESHOLD,
            # )
            logger.info("[Query]: %s", question.get("q"))
            for item_result in result:
                logger.info(f"[Item]: {item_result}")

            evaluation_res = evaluate_query_answer(question["must_contain"], result, question["answerable"])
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

    write_eval_report(evaluation_results, ranks, strategy, SimMethod.COSINE, MODEL)


if __name__ == "__main__":
    asyncio.run(run_input_check())
