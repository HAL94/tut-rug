import logging

from paradedb.sqlalchemy import pdb, search
from sqlalchemy import func, select

from app.core.database import session_manager
from app.core.logging import configure_logging
from app.models import Chunk
from app.rag.retrieval.helpers import normalize_bm25_query, query_to_terms

configure_logging()

logger = logging.getLogger("Keyword")


def keyword_answers_tsvector_cte(query: str, candidate_limit: int = 60):
    or_query = query_to_terms(query)

    search_query = func.websearch_to_tsquery(
        "english",
        or_query,
    )

    keyword_score = func.ts_rank(
        Chunk.tsv,
        search_query,
    )

    keyword_candidates_cte = (
        select(
            Chunk.id.label("chunk_id"),
            keyword_score.label("score"),
            func.row_number()
            .over(
                order_by=(
                    keyword_score.desc(),
                    Chunk.id.asc(),
                )
            )
            .label("rank"),
        )
        .where(Chunk.tsv.op("@@")(search_query))
        .order_by(keyword_score.desc(), Chunk.id.asc())
        .limit(candidate_limit)
        .cte("keyword_candidates")
    )

    return keyword_candidates_cte


def keyword_answers_bm25_cte(query: str, candidate_limit: int = 100):
    bm25_score = pdb.score(Chunk.id).label("score")
    keyword_candidates_bm25_cte = (
        select(
            Chunk.id.label("chunk_id"),
            Chunk.content,
            bm25_score,
            func.row_number()
            .over(
                order_by=(
                    bm25_score.desc(),
                    Chunk.id.asc(),
                )
            )
            .label("rank"),
        )
        .where(
            search.match_any(
                Chunk.content,
                normalize_bm25_query(query),
            )
        )
        .order_by(bm25_score.desc(), Chunk.id.asc())
        .limit(candidate_limit)
        .cte("keyword_candidates_bm25_cte")
    )

    return keyword_candidates_bm25_cte


async def test_keyword_answers_bm25_cte():
    query = "What is the recurring cadence of the CEO's town hall-style Q&A?"

    cte = keyword_answers_bm25_cte(query, candidate_limit=20)

    stmt = select(
        cte.c.chunk_id,
        cte.c.content,
        cte.c.score,
        cte.c.rank,
    ).order_by(cte.c.rank)

    async with session_manager.session() as session:
        result = (await session.execute(stmt)).all()
        logger.info(f"[BM25 query]: {query}")
        for item in result:
            logger.info(f"[BM25 Item]: {item}")
