from sqlalchemy import func, literal, select

from app.constants.chunk_strategies import ChunkStrategy
from app.models import Chunk


def semantic_answers_cte(
    query_embeddings: list[float],
    strategy: ChunkStrategy = ChunkStrategy.HYBRID,
    candidate_limit: int = 100,
    threshold: float = 0.7,
):
    semantic_similarity = literal(1.0) - Chunk.embedding.cosine_distance(query_embeddings)

    semantic_candidates_cte = (
        select(
            Chunk.id.label("chunk_id"),
            semantic_similarity.label("similarity"),
            func.row_number()
            .over(
                order_by=(
                    semantic_similarity.desc(),
                    Chunk.id.asc(),
                )
            )
            .label("rank"),
        )
        .where(
            Chunk.chunk_strategy == strategy.value,
            semantic_similarity >= threshold,
        )
        .order_by(
            semantic_similarity.desc(),
            Chunk.id.asc(),
        )
        .limit(candidate_limit)
        .cte("semantic_candidates")
    )

    return semantic_candidates_cte
